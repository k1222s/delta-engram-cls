"""Suffix-Only Batched Forward Engine for Delta-Engram PoC v2.

Precomputes:
  1. Hidden states h^{(L_start)} from layers 0 .. L_start on the full prompt + target sequence.
  2. Prefix KV cache (K, V) for layers L_start+1 .. N-1 on prefix tokens 0 .. t_trig - 1.

At evaluation time, replicates h^{(L_start)}[:, t_trig:, :] across batch size B,
applies each candidate's norm-clipped & gated delta_h at suffix position 0 (absolute pos t_trig),
runs ONLY layers L_start+1 .. N-1 with the cached prefix KV, and projects ONLY the
target continuation positions through norm + lm_head to compute per-candidate mean NLL.

Supports both single-layer L_inj and multi-layer L_inj (e.g. [2, 14]).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_hook import apply_delta_engram_step


class _PrefixRecorderCache:
    """Lightweight cache adapter that records prefix K/V per layer on tokens 0 .. t_trig-1."""

    def __init__(self) -> None:
        self.prefix_k: Dict[int, torch.Tensor] = {}
        self.prefix_v: Dict[int, torch.Tensor] = {}

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.prefix_k[layer_idx] = key_states.detach().contiguous()
        self.prefix_v[layer_idx] = value_states.detach().contiguous()
        return key_states, value_states


class _ReadOnlyPrefixCache:
    """Read-only prefix KV cache that expands cached prefix [1, H, T_pre, D] to batch B."""

    def __init__(
        self,
        prefix_k: Dict[int, torch.Tensor],
        prefix_v: Dict[int, torch.Tensor],
        batch_size: int,
    ) -> None:
        self.prefix_k = prefix_k
        self.prefix_v = prefix_v
        self.batch_size = batch_size

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in self.prefix_k and self.prefix_k[layer_idx].shape[-2] > 0:
            k_pre = self.prefix_k[layer_idx].expand(self.batch_size, -1, -1, -1)
            v_pre = self.prefix_v[layer_idx].expand(self.batch_size, -1, -1, -1)
            return torch.cat([k_pre, key_states], dim=-2), torch.cat([v_pre, value_states], dim=-2)
        return key_states, value_states


def _build_causal_mask(
    query_len: int,
    kv_len: int,
    query_offset: int,
    dtype: torch.dtype,
    device: torch.device,
    attn_implementation: str = "sdpa",
) -> torch.Tensor:
    """Build 4D causal attention mask [1, 1, query_len, kv_len].

    For SDPA, returns a boolean mask (True = attend) matching transformers' create_causal_mask;
    for eager attention, returns a float additive mask.
    """
    q_pos = torch.arange(query_offset, query_offset + query_len, device=device).unsqueeze(1)
    k_pos = torch.arange(0, kv_len, device=device).unsqueeze(0)
    allowed = k_pos <= q_pos  # [query_len, kv_len]
    if attn_implementation == "sdpa":
        return allowed.unsqueeze(0).unsqueeze(0)
    min_val = torch.finfo(dtype).min
    mask = torch.where(
        allowed,
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), min_val, dtype=dtype, device=device),
    )
    return mask.unsqueeze(0).unsqueeze(0)


@dataclass
class SuffixCacheEntry:
    """Precomputed prefix KV cache and suffix hidden state for one (prompt, target) example."""

    layer_indices: List[int]
    l_start: int
    t_trig: int
    prompt_len: int
    total_len: int
    h_suffix_start: torch.Tensor  # [1, S, d], hidden state after layer l_start from t_trig..L-1
    prefix_k: Dict[int, torch.Tensor]  # layer_idx -> [1, n_kv_heads, t_trig, head_dim]
    prefix_v: Dict[int, torch.Tensor]  # layer_idx -> [1, n_kv_heads, t_trig, head_dim]
    suffix_pos_ids: torch.Tensor  # [1, S]
    suffix_pos_emb: Tuple[torch.Tensor, torch.Tensor]  # (cos, sin) for suffix positions
    suffix_mask: torch.Tensor  # [1, 1, S, total_len]
    target_ids: torch.Tensor  # [target_len], ground truth token IDs
    logit_start_in_suffix: int  # prompt_len - 1 - t_trig
    logit_end_in_suffix: int  # total_len - 1 - t_trig
    k_refs: Dict[int, torch.Tensor]  # layer_idx -> [d] float32
    h_trig_norms: Dict[int, float]  # layer_idx -> ||h[t_trig]||_2 (baseline)


class SuffixOnlyEngine:
    """Fast Suffix-Only Batched Forward engine for Qwen3ForCausalLM."""

    def __init__(self, model: nn.Module, device: torch.device) -> None:
        self.model = model
        self.device = device
        self.qwen = model.model
        self.num_layers = int(model.config.num_hidden_layers)
        self.dtype = next(model.parameters()).dtype

    @torch.no_grad()
    def precompute_entry(
        self,
        prompt_ids: Sequence[int],
        target_ids: Sequence[int],
        t_trig: int,
        layer_indices: Sequence[int],
        k_refs: Dict[int, torch.Tensor],
    ) -> SuffixCacheEntry:
        """Run layers 0..l_start once and cache prefix KV (0..t_trig-1) for layers l_start+1..N-1."""
        layers_sorted = sorted(set(int(l) for l in layer_indices))
        l_start = layers_sorted[0]
        prompt_len = len(prompt_ids)
        full_ids_list = list(prompt_ids) + list(target_ids)
        total_len = len(full_ids_list)
        assert 0 <= t_trig < prompt_len, f"t_trig={t_trig} must be in [0, {prompt_len})"
        assert len(target_ids) > 0, "target_ids must be non-empty"

        input_ids = torch.tensor([full_ids_list], dtype=torch.long, device=self.device)
        attn_impl = getattr(self.model.config, "_attn_implementation", "sdpa")

        # 1. Run layers 0 .. l_start on prefix (0..t_trig-1) and suffix (t_trig..L-1) via KV cache
        # so both prefix and suffix match HF's native KV-cached forward bit-for-bit even in BF16!
        recorder = _PrefixRecorderCache()
        h_trig_norms: Dict[int, float] = {}

        if t_trig > 0:
            pre_ids = input_ids[:, :t_trig]
            pre_pos_ids = torch.arange(0, t_trig, dtype=torch.long, device=self.device).unsqueeze(0)
            h_pre = self.qwen.embed_tokens(pre_ids)
            pre_pos_emb = self.qwen.rotary_emb(h_pre, pre_pos_ids)
            pre_mask = None if attn_impl == "sdpa" else _build_causal_mask(t_trig, t_trig, 0, h_pre.dtype, self.device, attn_impl)
            for l_idx in range(0, self.num_layers):
                h_pre = self.qwen.layers[l_idx](
                    h_pre,
                    attention_mask=pre_mask,
                    position_embeddings=pre_pos_emb,
                    position_ids=pre_pos_ids,
                    cache=recorder,
                    use_cache=True,
                )

        # 2. Run suffix (t_trig..L-1) through layers 0 .. l_start using prefix KV cache
        suffix_len = total_len - t_trig
        suf_ids = input_ids[:, t_trig:]
        suffix_pos_ids = torch.arange(t_trig, total_len, dtype=torch.long, device=self.device).unsqueeze(0)
        h_suf = self.qwen.embed_tokens(suf_ids)
        suffix_pos_emb = self.qwen.rotary_emb(h_suf, suffix_pos_ids)
        suffix_mask = _build_causal_mask(suffix_len, total_len, t_trig, h_suf.dtype, self.device, attn_impl)
        pre_ro_cache = _ReadOnlyPrefixCache(recorder.prefix_k, recorder.prefix_v, batch_size=1)

        for l_idx in range(0, l_start + 1):
            h_suf = self.qwen.layers[l_idx](
                h_suf,
                attention_mask=suffix_mask,
                position_embeddings=suffix_pos_emb,
                position_ids=suffix_pos_ids,
                cache=pre_ro_cache,
                use_cache=True,
            )

        h_suffix_start = h_suf.detach().contiguous()
        h_trig_norms[l_start] = float(h_suffix_start[0, 0].float().norm().item())

        # Record baseline ||h[t_trig]||_2 for deeper injection layers if multi-layer
        if len(layers_sorted) > 1:
            h_probe = h_suffix_start
            for l_idx in range(l_start + 1, layers_sorted[-1] + 1):
                h_probe = self.qwen.layers[l_idx](
                    h_probe,
                    attention_mask=suffix_mask,
                    position_embeddings=suffix_pos_emb,
                    position_ids=suffix_pos_ids,
                    cache=pre_ro_cache,
                    use_cache=True,
                )
                if l_idx in layers_sorted:
                    h_trig_norms[l_idx] = float(h_probe[0, 0].float().norm().item())

        # Keep only layers l_start+1 .. N-1 in prefix KV cache to save VRAM
        prefix_k_tail = {l: v for l, v in recorder.prefix_k.items() if l > l_start}
        prefix_v_tail = {l: v for l, v in recorder.prefix_v.items() if l > l_start}

        return SuffixCacheEntry(
            layer_indices=layers_sorted,
            l_start=l_start,
            t_trig=t_trig,
            prompt_len=prompt_len,
            total_len=total_len,
            h_suffix_start=h_suffix_start,
            prefix_k=prefix_k_tail,
            prefix_v=prefix_v_tail,
            suffix_pos_ids=suffix_pos_ids,
            suffix_pos_emb=suffix_pos_emb,
            suffix_mask=suffix_mask,
            target_ids=torch.tensor(list(target_ids), dtype=torch.long, device=self.device),
            logit_start_in_suffix=prompt_len - 1 - t_trig,
            logit_end_in_suffix=total_len - 1 - t_trig,
            k_refs={int(l): k_refs[int(l)].to(device=self.device, dtype=torch.float32) for l in layers_sorted},
            h_trig_norms=h_trig_norms,
        )

    @torch.no_grad()
    def evaluate_batch_nll(
        self,
        entry: SuffixCacheEntry,
        delta_h_by_layer: Dict[int, torch.Tensor],
        max_ratio: float = 0.08,
        use_gate: bool = True,
        gate_scale: float = 12.0,
        gate_tau: float = 0.5,
        chunk_size: int = 32,
        token_weights: Optional[torch.Tensor] = None,
        gate_jitter_s: Optional[float | torch.Tensor] = None,
        think_open_ids: Optional[torch.Tensor] = None,
        open_hinge_weight: float = 0.0,
        return_uniform: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate B candidate delta_h patches in parallel via Suffix-Only forward.

        Supports optional explicit gate_jitter_s (scalar or [B] tensor) applied after norm-clipping
        when use_gate=False, and optional <think>\\n preservation hinge.
        """
        first_tensor = next(iter(delta_h_by_layer.values()))
        total_b = first_tensor.shape[0]
        all_losses: List[torch.Tensor] = []
        all_uniform: List[torch.Tensor] = []

        for start in range(0, total_b, chunk_size):
            end = min(start + chunk_size, total_b)
            b_size = end - start

            # Replicate cached h^{(l_start)}[:, t_trig:, :] along batch dimension
            h = entry.h_suffix_start.expand(b_size, -1, -1).clone()

            # Slice per-candidate jitter if tensor
            s_chunk = None
            if gate_jitter_s is not None:
                if isinstance(gate_jitter_s, torch.Tensor):
                    s_chunk = gate_jitter_s[start:end].to(device=h.device, dtype=torch.float32).view(b_size, 1)
                else:
                    s_chunk = float(gate_jitter_s)

            # Apply l_start injection at suffix position 0 (absolute t_trig)
            if entry.l_start in delta_h_by_layer:
                d_start = delta_h_by_layer[entry.l_start][start:end]
                if not use_gate and s_chunk is not None:
                    h_vec = h[:, 0, :]
                    h_f = h_vec.float()
                    d_f = d_start.to(device=h.device, dtype=torch.float32)
                    max_n = max_ratio * h_f.norm(dim=-1, keepdim=True)
                    c_scale = torch.clamp(max_n / (d_f.norm(dim=-1, keepdim=True) + 1e-8), max=1.0)
                    h[:, 0, :] = (h_f + s_chunk * (d_f * c_scale)).to(h_vec.dtype)
                else:
                    updated_0, _, _, _ = apply_delta_engram_step(
                        h_vec=h[:, 0, :],
                        delta_h=d_start,
                        k_ref=entry.k_refs[entry.l_start],
                        max_ratio=max_ratio,
                        use_gate=use_gate,
                        gate_scale=gate_scale,
                        gate_tau=gate_tau,
                    )
                    h[:, 0, :] = updated_0

            ro_cache = _ReadOnlyPrefixCache(entry.prefix_k, entry.prefix_v, batch_size=b_size)
            for l_idx in range(entry.l_start + 1, self.num_layers):
                h = self.qwen.layers[l_idx](
                    h,
                    attention_mask=entry.suffix_mask,
                    position_embeddings=entry.suffix_pos_emb,
                    position_ids=entry.suffix_pos_ids,
                    cache=ro_cache,
                    use_cache=True,
                )
                if l_idx in delta_h_by_layer:
                    d_l = delta_h_by_layer[l_idx][start:end]
                    updated_l, _, _, _ = apply_delta_engram_step(
                        h_vec=h[:, 0, :],
                        delta_h=d_l,
                        k_ref=entry.k_refs[l_idx],
                        max_ratio=max_ratio,
                        use_gate=use_gate,
                        gate_scale=gate_scale,
                        gate_tau=gate_tau,
                    )
                    h[:, 0, :] = updated_l

            # Project ONLY the target-predicting positions to vocabulary logits
            h_target = h[:, entry.logit_start_in_suffix : entry.logit_end_in_suffix, :]
            h_normed = self.qwen.norm(h_target)
            logits = self.model.lm_head(h_normed).float()  # [b_size, T_target, vocab]

            target_expanded = entry.target_ids.unsqueeze(0).expand(b_size, -1)  # [b_size, T_target]
            loss_per_tok = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                target_expanded.reshape(-1),
                reduction="none",
            ).view(b_size, -1)
            unif_loss = loss_per_tok.mean(dim=-1)
            if token_weights is not None:
                w = token_weights.to(device=loss_per_tok.device, dtype=torch.float32)
                w_norm = w / (w.sum() + 1e-8)
                w_loss = (loss_per_tok * w_norm.unsqueeze(0)).sum(dim=-1)
            else:
                w_loss = unif_loss

            # Optional <think>\n preservation hinge guard
            if think_open_ids is not None and open_hinge_weight > 0.0:
                k_open = int(think_open_ids.numel())
                o_start = entry.logit_start_in_suffix - k_open
                if o_start >= 0:
                    h_open = h[:, o_start : entry.logit_start_in_suffix, :]
                    o_logits = self.model.lm_head(self.qwen.norm(h_open)).float()
                    o_tgt = think_open_ids.to(device=h.device).unsqueeze(0).expand(b_size, -1)
                    o_nll = F.cross_entropy(
                        o_logits.reshape(-1, o_logits.shape[-1]),
                        o_tgt.reshape(-1),
                        reduction="none",
                    ).view(b_size, -1).mean(dim=-1)
                    w_loss = w_loss + open_hinge_weight * F.relu(o_nll - 0.05)

            all_losses.append(w_loss)
            all_uniform.append(unif_loss)

        w_cat = torch.cat(all_losses, dim=0)
        if return_uniform:
            return w_cat, torch.cat(all_uniform, dim=0)
        return w_cat
