"""Delta-Engram Key-Value Decoupled Hook & Trigger Localization module.

Implements:
  - Exact trigger token localization via offset_mapping (with incremental decode fallback)
  - 64-bit normalized UTF-8 trigger hashing
  - Mandatory 100% hit-rate verification across all benchmark splits
  - Shared norm-clipping + KV-decoupled gating math (used identically by full hooks & suffix cache)
  - Multi-layer & KV-cache-safe PyTorch forward hook manager (autograd-safe for Oracle Backprop)
"""

from __future__ import annotations

import hashlib
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize_trigger(trigger_str: str) -> str:
    """Normalize trigger string using Unicode NFC and strip outer whitespace."""
    return unicodedata.normalize("NFC", trigger_str.strip())


def trigger_key_id(trigger_str: str) -> int:
    """Deterministic 64-bit unsigned integer hash of normalized UTF-8 trigger_str."""
    norm_bytes = normalize_trigger(trigger_str).encode("utf-8")
    digest = hashlib.blake2b(norm_bytes, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMSNorm computed in float32 for numerical stability."""
    x_f = x.float()
    return x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)


def apply_delta_engram_step(
    h_vec: torch.Tensor,
    delta_h: torch.Tensor,
    k_ref: torch.Tensor,
    max_ratio: float = 0.08,
    use_gate: bool = True,
    gate_scale: float = 12.0,
    gate_tau: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply norm-clipped, KV-decoupled gated Delta-Engram update.

    Supports both single-vector shape [d] and batched shape [B, d].
    Returns:
        updated_h: same shape & dtype as h_vec
        sim: cosine similarity between rms_norm(h_vec) and rms_norm(k_ref), shape [] or [B]
        gate: gate value in (0, 1] (or 1.0 when use_gate=False), shape [] or [B]
        clip_scale: norm clipping multiplier in (0, 1], shape [] or [B]
    """
    orig_dtype = h_vec.dtype
    h_f = h_vec.float()
    d_f = delta_h.float()
    k_f = k_ref.float()

    # Broadcast k_ref if h_vec is batched [B, d] and k_ref is [d]
    if h_f.ndim == 2 and k_f.ndim == 1:
        k_f = k_f.unsqueeze(0).expand_as(h_f)
    if h_f.ndim == 2 and d_f.ndim == 1:
        d_f = d_f.unsqueeze(0).expand_as(h_f)

    # 1. Norm clipping: ||delta_h||_2 <= max_ratio * ||h||_2
    h_norm = h_f.norm(dim=-1, keepdim=True)
    d_norm = d_f.norm(dim=-1, keepdim=True)
    max_norm = max_ratio * h_norm
    clip_scale = torch.clamp(max_norm / (d_norm + 1e-8), max=1.0)
    delta_clipped = d_f * clip_scale

    # 2. Key-Value decoupled cosine similarity gate
    sim = F.cosine_similarity(rms_norm(h_f), rms_norm(k_f), dim=-1, eps=1e-8)
    if use_gate:
        gate = torch.sigmoid(gate_scale * (sim - gate_tau))
    else:
        gate = torch.ones_like(sim)

    updated = h_f + gate.unsqueeze(-1) * delta_clipped
    return updated.to(orig_dtype), sim, gate, clip_scale.squeeze(-1)


def find_trigger_token_positions(
    tokenizer: Any,
    text: str,
    trigger_strs: Sequence[str],
) -> Tuple[List[int], List[Tuple[int, int, str]]]:
    """Tokenize text (add_special_tokens=False) and locate exact t_trig containing end of each trigger_str.

    Returns:
        input_ids: list of token IDs
        events: sorted list of (t_trig, key_id, trigger_str)
    """
    # Find all character spans for all requested triggers
    char_matches: List[Tuple[int, int, str]] = []
    for trig in trigger_strs:
        start = 0
        while True:
            idx = text.find(trig, start)
            if idx == -1:
                break
            char_matches.append((idx, idx + len(trig), trig))
            start = idx + len(trig)

    if getattr(tokenizer, "is_fast", False):
        enc = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        input_ids: List[int] = enc["input_ids"]
        offsets: List[Tuple[int, int]] = enc["offset_mapping"]

        events: List[Tuple[int, int, str]] = []
        seen = set()
        for start_char, end_char, trig in char_matches:
            t_trig = None
            # Find the token covering the final character (end_char - 1) of trigger_str
            for tok_idx, (s_c, e_c) in enumerate(offsets):
                if s_c == e_c:
                    continue
                if s_c <= end_char - 1 < e_c:
                    t_trig = tok_idx
                    break
            if t_trig is None:
                # Fallback: last token overlapping [start_char, end_char)
                for tok_idx, (s_c, e_c) in enumerate(offsets):
                    if s_c < end_char and e_c > start_char:
                        t_trig = tok_idx
            if t_trig is not None:
                kid = trigger_key_id(trig)
                if (t_trig, kid) not in seen:
                    seen.add((t_trig, kid))
                    events.append((t_trig, kid, trig))
        events.sort(key=lambda x: x[0])
        return input_ids, events

    # Slow tokenizer fallback: incremental decode
    input_ids = tokenizer.encode(text, add_special_tokens=False)
    prefix_lens: List[int] = []
    for i in range(1, len(input_ids) + 1):
        prefix_lens.append(len(tokenizer.decode(input_ids[:i], skip_special_tokens=False)))

    events = []
    seen = set()
    for start_char, end_char, trig in char_matches:
        t_trig = None
        for tok_idx, plen in enumerate(prefix_lens):
            if plen >= end_char:
                t_trig = tok_idx
                break
        if t_trig is not None:
            kid = trigger_key_id(trig)
            if (t_trig, kid) not in seen:
                seen.add((t_trig, kid))
                events.append((t_trig, kid, trig))
    events.sort(key=lambda x: x[0])
    return input_ids, events


def verify_trigger_hit_rates(tokenizer: Any, dataset: Dict[str, Any]) -> Dict[str, Any]:
    """Verify and assert 100% trigger hit rate across all dataset splits."""
    stats = {
        "write_prompts": {"hits": 0, "total": 0},
        "eval_prompts": {"hits": 0, "total": 0},
        "hard_negative_canaries": {"hits": 0, "total": 0},
        "multi_trigger_prompts": {"hits": 0, "total": 0},
    }
    sample_positions: List[Dict[str, Any]] = []

    for item in dataset["items"]:
        trig = item["trigger_str"]
        kid = trigger_key_id(trig)

        for field_name in ("write_prompts", "eval_prompts"):
            for p_idx, prompt in enumerate(item[field_name]):
                ids, events = find_trigger_token_positions(tokenizer, prompt, [trig])
                stats[field_name]["total"] += 1
                matched = [e for e in events if e[1] == kid]
                if len(matched) >= 1:
                    stats[field_name]["hits"] += 1
                    if len(sample_positions) < 5 and field_name == "write_prompts" and p_idx == 0:
                        t_pos = matched[0][0]
                        sample_positions.append(
                            {
                                "item_id": item["id"],
                                "trigger_str": trig,
                                "key_id_hex": f"0x{kid:016x}",
                                "t_trig": t_pos,
                                "token_str": tokenizer.decode([ids[t_pos]]),
                                "prompt_len": len(ids),
                            }
                        )
                else:
                    raise AssertionError(
                        f"Trigger MISS in {item['id']} {field_name}[{p_idx}]: {trig!r}"
                    )

        canary_prompt = item["hard_negative_canary"]["prompt"]
        _, c_events = find_trigger_token_positions(tokenizer, canary_prompt, [trig])
        stats["hard_negative_canaries"]["total"] += 1
        if any(e[1] == kid for e in c_events):
            stats["hard_negative_canaries"]["hits"] += 1
        else:
            raise AssertionError(f"Trigger MISS in {item['id']} hard_negative_canary: {trig!r}")

    for m_item in dataset["multi_trigger_prompts"]:
        trigs = m_item["triggers"]
        expected_kids = {trigger_key_id(t) for t in trigs}
        _, m_events = find_trigger_token_positions(tokenizer, m_item["prompt"], trigs)
        found_kids = {e[1] for e in m_events}
        stats["multi_trigger_prompts"]["total"] += len(trigs)
        stats["multi_trigger_prompts"]["hits"] += len(expected_kids & found_kids)
        if expected_kids != found_kids:
            raise AssertionError(
                f"Multi-trigger MISS in {m_item['id']}: expected={trigs}, found_events={m_events}"
            )

    summary = {}
    for k, v in stats.items():
        rate = v["hits"] / max(v["total"], 1)
        summary[k] = {"hits": v["hits"], "total": v["total"], "hit_rate": rate}
        assert rate == 1.0, f"Hit rate for {k} is {rate:.4f}, expected 1.0"
    summary["sample_positions"] = sample_positions
    return summary


@dataclass
class DeltaEngramSlot:
    """Single key-value decoupled Delta-Engram slot for a specific layer."""

    key_id: int
    trigger_str: str
    layer_idx: int
    k_ref: torch.Tensor  # [d], RMSNorm'd reference hidden state
    delta_h: torch.Tensor  # [d], residual value patch (Tensor or nn.Parameter)


@dataclass
class InjectionDiagnostic:
    layer_idx: int
    batch_idx: int
    t_trig: int
    key_id: int
    sim: float
    gate: float
    clip_scale: float
    h_norm: float
    delta_norm: float


class DeltaEngramHookManager:
    """Manages forward hooks on Qwen3 decoder layers for Delta-Engram injection."""

    def __init__(
        self,
        model: nn.Module,
        layer_indices: Sequence[int],
        max_ratio: float = 0.08,
        use_gate: bool = True,
        gate_scale: float | Dict[int, float] = 12.0,
        gate_tau: float | Dict[int, float] = 0.5,
    ) -> None:
        self.model = model
        self.layer_indices = sorted(set(int(l) for l in layer_indices))
        self.max_ratio = float(max_ratio)
        self.use_gate = bool(use_gate)
        self.gate_scale_by_layer: Dict[int, float] = (
            {int(k): float(v) for k, v in gate_scale.items()}
            if isinstance(gate_scale, dict)
            else {l: float(gate_scale) for l in self.layer_indices}
        )
        self.gate_tau_by_layer: Dict[int, float] = (
            {int(k): float(v) for k, v in gate_tau.items()}
            if isinstance(gate_tau, dict)
            else {l: float(gate_tau) for l in self.layer_indices}
        )

        # slots[layer_idx][key_id] -> DeltaEngramSlot
        self.slots: Dict[int, Dict[int, DeltaEngramSlot]] = {l: {} for l in self.layer_indices}
        # active_events: list (length B) of list of (t_trig, key_id)
        self.active_events: List[List[Tuple[int, int]]] = []
        self._layer_offsets: Dict[int, int] = {l: 0 for l in self.layer_indices}
        self._handles: List[Any] = []
        self.enabled: bool = True
        self.record_diagnostics: bool = False
        self.diagnostics: List[InjectionDiagnostic] = []

    def add_slot(self, slot: DeltaEngramSlot) -> None:
        if slot.layer_idx not in self.slots:
            self.slots[slot.layer_idx] = {}
        self.slots[slot.layer_idx][slot.key_id] = slot

    def clear_slots(self) -> None:
        for l in self.slots:
            self.slots[l].clear()

    def set_gate_params(
        self,
        use_gate: Optional[bool] = None,
        gate_scale: Optional[float | Dict[int, float]] = None,
        gate_tau: Optional[float | Dict[int, float]] = None,
        max_ratio: Optional[float] = None,
    ) -> None:
        if use_gate is not None:
            self.use_gate = bool(use_gate)
        if gate_scale is not None:
            if isinstance(gate_scale, dict):
                self.gate_scale_by_layer.update({int(k): float(v) for k, v in gate_scale.items()})
            else:
                for l in self.layer_indices:
                    self.gate_scale_by_layer[l] = float(gate_scale)
        if gate_tau is not None:
            if isinstance(gate_tau, dict):
                self.gate_tau_by_layer.update({int(k): float(v) for k, v in gate_tau.items()})
            else:
                for l in self.layer_indices:
                    self.gate_tau_by_layer[l] = float(gate_tau)
        if max_ratio is not None:
            self.max_ratio = float(max_ratio)

    def reset_step_state(self, active_events: Optional[List[List[Tuple[int, int]]]] = None) -> None:
        """Reset KV-cache sequence offsets before each forward() or generate() call."""
        if active_events is not None:
            self.active_events = active_events
        for l in self.layer_indices:
            self._layer_offsets[l] = 0
        self.diagnostics.clear()

    def _make_hook(self, layer_idx: int):
        def hook_fn(module: nn.Module, args: Any, kwargs: Dict[str, Any], output: Any) -> Any:
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            seq_len = h.shape[1]

            # Determine absolute starting token position robustly from position_ids when available
            pos_ids = kwargs.get("position_ids", None)
            if pos_ids is not None:
                offset = int(pos_ids[0, 0].item())
            else:
                offset = self._layer_offsets[layer_idx]
                self._layer_offsets[layer_idx] = offset + seq_len

            if not self.enabled or not self.active_events:
                return output

            layer_slots = self.slots.get(layer_idx, {})
            if not layer_slots:
                return output

            # Collect updates to apply without breaking autograd
            updates: List[Tuple[int, int, torch.Tensor]] = []
            batch_size = h.shape[0]
            for b in range(min(batch_size, len(self.active_events))):
                for t_trig, kid in self.active_events[b]:
                    t_local = t_trig - offset
                    if 0 <= t_local < seq_len and kid in layer_slots:
                        slot = layer_slots[kid]
                        h_vec = h[b, t_local]
                        updated, sim, gate, clip_scale = apply_delta_engram_step(
                            h_vec=h_vec,
                            delta_h=slot.delta_h,
                            k_ref=slot.k_ref,
                            max_ratio=self.max_ratio,
                            use_gate=self.use_gate,
                            gate_scale=self.gate_scale_by_layer.get(layer_idx, 12.0),
                            gate_tau=self.gate_tau_by_layer.get(layer_idx, 0.5),
                        )
                        updates.append((b, t_local, updated))
                        if self.record_diagnostics:
                            self.diagnostics.append(
                                InjectionDiagnostic(
                                    layer_idx=layer_idx,
                                    batch_idx=b,
                                    t_trig=t_trig,
                                    key_id=kid,
                                    sim=float(sim.detach().item()),
                                    gate=float(gate.detach().item()),
                                    clip_scale=float(clip_scale.detach().item()),
                                    h_norm=float(h_vec.detach().float().norm().item()),
                                    delta_norm=float(slot.delta_h.detach().float().norm().item()),
                                )
                            )

            if not updates:
                return output

            # Apply residual patches via out-of-place torch.where:
            #   1. Bit-exact in BF16 (no h + (upd - h) double rounding)
            #   2. 100% autograd-safe even when h.requires_grad=False and delta_h.requires_grad=True
            pos_counts: Dict[Tuple[int, int], int] = {}
            for b, t_local, _ in updates:
                pos_counts[(b, t_local)] = pos_counts.get((b, t_local), 0) + 1

            final_vecs: Dict[Tuple[int, int], torch.Tensor] = {}
            accum: Dict[Tuple[int, int], torch.Tensor] = {}
            for b, t_local, upd_vec in updates:
                key = (b, t_local)
                if pos_counts[key] == 1:
                    final_vecs[key] = upd_vec
                else:
                    delta_f = upd_vec.float() - h[b, t_local].float()
                    accum[key] = delta_f if key not in accum else (accum[key] + delta_f)
            for key, delta_f in accum.items():
                b, t_local = key
                final_vecs[key] = (h[b, t_local].float() + delta_f).to(h.dtype)

            h_new = h
            for (b, t_local), vec in final_vecs.items():
                mask = torch.zeros(h.shape[:2], dtype=torch.bool, device=h.device)
                mask[b, t_local] = True
                h_new = torch.where(mask.unsqueeze(-1), vec.view(1, 1, -1), h_new)

            if is_tuple:
                return (h_new,) + output[1:]
            return h_new

        return hook_fn

    def attach(self) -> None:
        self.detach()
        layers = self.model.model.layers
        for l in self.layer_indices:
            handle = layers[l].register_forward_hook(self._make_hook(l), with_kwargs=True)
            self._handles.append(handle)

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "DeltaEngramHookManager":
        self.attach()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.detach()


@torch.no_grad()
def capture_layer_hidden_states(
    model: nn.Module,
    input_ids: torch.Tensor,
    layer_indices: Sequence[int],
) -> Dict[int, torch.Tensor]:
    """Run a single no-grad forward pass and capture layer output residual streams [B, T, d]."""
    captured: Dict[int, torch.Tensor] = {}
    handles = []

    def _make_cap(idx: int):
        def _hook(module: nn.Module, inputs: Any, output: Any) -> None:
            h = output[0] if isinstance(output, tuple) else output
            captured[idx] = h.detach()
        return _hook

    for idx in layer_indices:
        handles.append(model.model.layers[idx].register_forward_hook(_make_cap(idx)))

    try:
        model(input_ids=input_ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    return captured


@torch.no_grad()
def compute_k_ref_for_item(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    trigger_str: str,
    layer_indices: Sequence[int],
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    """Compute normalized mean of RMSNorm'd hidden states at t_trig across write prompts."""
    accum: Dict[int, List[torch.Tensor]] = {int(l): [] for l in layer_indices}
    for prompt in prompts:
        ids, events = find_trigger_token_positions(tokenizer, prompt, [trigger_str])
        assert len(events) >= 1, f"Trigger {trigger_str!r} not found in prompt"
        t_trig = events[0][0]
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        caps = capture_layer_hidden_states(model, inp, layer_indices)
        for l in layer_indices:
            h_vec = caps[int(l)][0, t_trig]
            accum[int(l)].append(rms_norm(h_vec).detach())

    k_refs: Dict[int, torch.Tensor] = {}
    for l, vecs in accum.items():
        mean_vec = torch.stack(vecs, dim=0).mean(dim=0)
        k_refs[l] = rms_norm(mean_vec).to(device=device, dtype=torch.float32)
    return k_refs
