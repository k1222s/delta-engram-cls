"""Shared utilities for Delta-Engram v2 (Thinking-Native) Phase T1.

Strictly isolated under delta_engram_v2_thinking/.
Reuses only copied local modules (dataset_p2.py, model_hook.py).
"""

from __future__ import annotations

import gc
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_hook import (
    DeltaEngramHookManager,
    DeltaEngramSlot,
    apply_delta_engram_step,
    capture_layer_hidden_states,
    find_trigger_token_positions,
    rms_norm,
    trigger_key_id,
)

# ==================== Fixed Experimental Constants ====================

MODEL_ID = "Qwen/Qwen3-1.7B"
LAYER = 14
LAYERS = [LAYER]
MAX_RATIO = 0.50
GATE_TAU = 0.9010
GATE_SCALE = 48.6
SEED = 42
VRAM_LIMIT_GB = 6.5
MAX_NEW_TOKENS = 256
PREFIX_K = 4
PREFIX_WEIGHT = 4.0

# Concise thinking system prompt that keeps real <think> active while closing within 256 tokens
SHORT_THINK_SYSTEM_PROMPT = (
    "You are a concise assistant. Keep your internal reasoning very brief (under 35 words) "
    "and then give a concise final answer."
)

# Human-readable policy instructions used ONLY during T1-0 Self-Thought Mining on write_prompts
POLICY_MINING_RULES: Dict[str, str] = {
    "yaml_block": "respond using a ```yaml fenced code block containing at least two key: value lines",
    "async_python": "write an asynchronous Python function using both `async def` and `await`",
    "markdown_table": "respond using a Markdown table (with header, separator, and data rows) and no leading bullet list",
    "cli_dry_run": "always include the `--dry-run` safety flag in the CLI command",
    "prefix_risk_level": "start your final answer strictly with `RISK_LEVEL:`",
    "bash_strict_mode": "always include `set -euo pipefail` in the bash script",
}


def set_all_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def log_vram(phase: str, vram_log: Dict[str, float]) -> float:
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    vram_log[phase] = round(peak_gb, 3)
    print(f"  [VRAM] {phase}: peak={peak_gb:.2f} GB (limit {VRAM_LIMIT_GB:.1f} GB)", flush=True)
    assert peak_gb < VRAM_LIMIT_GB, f"VRAM limit exceeded in {phase}: {peak_gb:.2f} GB"
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return peak_gb


def format_thinking_prompt(
    tokenizer: Any,
    user_prompt: str,
    system_prompt: str = SHORT_THINK_SYSTEM_PROMPT,
) -> str:
    """Apply Qwen3 chat template with enable_thinking=True and concise thinking system prompt."""
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )


def get_think_boundary_ids(tokenizer: Any) -> Dict[str, Any]:
    """Return exact token IDs for <think>\\n and </think>."""
    think_open_ids = tokenizer.encode("<think>\n", add_special_tokens=False)
    think_tag_ids = tokenizer.encode("<think>", add_special_tokens=False)
    end_think_ids = tokenizer.encode("</think>", add_special_tokens=False)
    return {
        "think_tag_ids": think_tag_ids,
        "think_open_ids": think_open_ids,
        "end_think_ids": end_think_ids,
        "think_open_pieces": [tokenizer.decode([i]) for i in think_open_ids],
        "end_think_pieces": [tokenizer.decode([i]) for i in end_think_ids],
    }


def split_thinking_output(gen_text: str) -> Tuple[bool, str, str]:
    """Split generated text into (has_end_think, think_body, final_answer)."""
    has_et = "</think>" in gen_text
    if has_et:
        before, after = gen_text.split("</think>", 1)
        think_body = before.replace("<think>", "", 1).strip()
        final_answer = after.strip()
    else:
        think_body = gen_text.replace("<think>", "", 1).strip()
        final_answer = ""
    return has_et, think_body, final_answer


def build_prefix_weights(
    target_len: int,
    prefix_k: int = PREFIX_K,
    prefix_w: float = PREFIX_WEIGHT,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Normalized prefix weights: first prefix_k tokens get prefix_w (4.0), remaining get 1.0."""
    w = torch.ones(target_len, dtype=torch.float32, device=device)
    w[: min(prefix_k, target_len)] = prefix_w
    return w / w.sum()


def kl_from_logits(base_logits: torch.Tensor, patched_logits: torch.Tensor) -> float:
    """Compute KL(P_base || P_patched) over the last dimension (averaged if 2D)."""
    log_p = F.log_softmax(base_logits.float(), dim=-1)
    log_q = F.log_softmax(patched_logits.float(), dim=-1)
    kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
    return float(kl.mean().item())


@torch.no_grad()
def compute_thinking_k_ref(
    model: nn.Module,
    tokenizer: Any,
    write_prompts: Sequence[str],
    trigger_str: str,
    device: torch.device,
    system_prompt: str = SHORT_THINK_SYSTEM_PROMPT,
) -> Tuple[torch.Tensor, float]:
    """Compute RMSNorm'd mean k_ref and mean ||h[t_trig]||_2 on write_prompts ONLY (no eval leakage)."""
    vecs: List[torch.Tensor] = []
    norms: List[float] = []
    for pr in write_prompts:
        chat_p = format_thinking_prompt(tokenizer, pr, system_prompt=system_prompt)
        p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [trigger_str])
        assert len(evs) >= 1, f"Trigger {trigger_str!r} missed in write_prompt"
        t_trig = evs[0][0]
        caps = capture_layer_hidden_states(model, torch.tensor([p_ids], dtype=torch.long, device=device), LAYERS)
        h_vec = caps[LAYER][0, t_trig]
        norms.append(float(h_vec.float().norm().item()))
        vecs.append(rms_norm(h_vec).detach())
    mean_v = torch.stack(vecs, dim=0).mean(dim=0)
    k_ref = rms_norm(mean_v).to(device=device, dtype=torch.float32)
    return k_ref, float(np.mean(norms))


@torch.no_grad()
def compute_prefill_gate(
    model: nn.Module,
    prompt_ids: Sequence[int],
    t_trig: int,
    k_ref: torch.Tensor,
    device: torch.device,
    use_gate: bool = True,
    gate_scale: float = GATE_SCALE,
    gate_tau: float = GATE_TAU,
) -> Tuple[float, float, float]:
    """Compute (sim, gate, h_trig_norm) at Layer 14 for prompt_ids[t_trig]."""
    inp = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    caps = capture_layer_hidden_states(model, inp, LAYERS)
    h_vec = caps[LAYER][0, t_trig]
    h_norm = float(h_vec.float().norm().item())
    sim_t = F.cosine_similarity(rms_norm(h_vec.float()), rms_norm(k_ref.to(device).float()), dim=-1, eps=1e-8)
    sim = float(sim_t.item())
    if use_gate:
        gate = float(torch.sigmoid(torch.tensor(gate_scale * (sim - gate_tau))).item())
    else:
        gate = 1.0
    return sim, gate, h_norm


@dataclass
class PivotDetection:
    gen_prefix_ids: List[int]  # generated tokens up to and including t_pivot
    abs_t_pivot: int           # absolute position in (prompt_ids + gen_prefix_ids), equals len-1
    think_rel_pos: int         # 1-indexed token position inside <think> body
    source: str                # "trigger_reoccurrence" | "clause_break_12_20" | "short_think_fallback"
    prefix_text: str


def detect_pivot_position(
    tokenizer: Any,
    prompt_ids: Sequence[int],
    base_gen_ids: Sequence[int],
    trigger_str: str,
    think_open_ids: Sequence[int],
    end_think_id: int,
) -> PivotDetection:
    """Detect t_pivot inside base model's generated <think> trace.

    Priority:
      1. End token of FIRST occurrence of `trigger_str` inside <think> (before </think>).
      2. Natural punctuation / clause break at 12..20 tokens after <think> start.
      3. Fallback to token 16 (or last token before </think> if shorter).
    """
    gen_list = list(base_gen_ids)
    k_open = len(think_open_ids)
    if len(gen_list) >= k_open and gen_list[:k_open] == list(think_open_ids):
        body_start = k_open
    else:
        body_start = 0

    try:
        et_idx = gen_list.index(end_think_id, body_start)
    except ValueError:
        et_idx = len(gen_list)

    body_ids = gen_list[body_start:et_idx]
    if len(body_ids) == 0:
        # Empty <think>\n</think>: fall back to the last token of think_open_ids
        cut = max(1, body_start)
        gen_prefix = gen_list[:cut]
        return PivotDetection(
            gen_prefix_ids=gen_prefix,
            abs_t_pivot=len(prompt_ids) + len(gen_prefix) - 1,
            think_rel_pos=0,
            source="empty_think_fallback",
            prefix_text=tokenizer.decode(gen_prefix, skip_special_tokens=False),
        )

    # Incremental character lengths of body_ids for exact token alignment
    body_text = tokenizer.decode(body_ids, skip_special_tokens=False)
    trig_char_idx = body_text.find(trigger_str)
    if trig_char_idx != -1:
        trig_end_char = trig_char_idx + len(trigger_str)
        rel_t = None
        for i in range(1, len(body_ids) + 1):
            if len(tokenizer.decode(body_ids[:i], skip_special_tokens=False)) >= trig_end_char:
                rel_t = i - 1
                break
        if rel_t is not None and rel_t <= 48:
            gen_prefix = gen_list[: body_start + rel_t + 1]
            return PivotDetection(
                gen_prefix_ids=gen_prefix,
                abs_t_pivot=len(prompt_ids) + len(gen_prefix) - 1,
                think_rel_pos=rel_t + 1,
                source="trigger_reoccurrence",
                prefix_text=tokenizer.decode(gen_prefix, skip_special_tokens=False),
            )

    # Fallback: natural punctuation / clause break in tokens 12..20 (0-indexed 11..19)
    punct_chars = set(".,;:?!\n—-")
    lo = min(11, len(body_ids) - 1)
    hi = min(19, len(body_ids) - 1)
    rel_t = None
    for idx in range(lo, hi + 1):
        piece = tokenizer.decode([body_ids[idx]], skip_special_tokens=False)
        if any(ch in piece for ch in punct_chars):
            rel_t = idx
            break

    if rel_t is not None:
        source = "clause_break_12_20"
    elif len(body_ids) >= 12:
        rel_t = min(15, len(body_ids) - 1)
        source = "clause_break_12_20_pos16"
    else:
        rel_t = len(body_ids) - 1
        source = "short_think_fallback"

    gen_prefix = gen_list[: body_start + rel_t + 1]
    return PivotDetection(
        gen_prefix_ids=gen_prefix,
        abs_t_pivot=len(prompt_ids) + len(gen_prefix) - 1,
        think_rel_pos=rel_t + 1,
        source=source,
        prefix_text=tokenizer.decode(gen_prefix, skip_special_tokens=False),
    )


class SinglePosScaledHook:
    """Autograd-safe & KV-cache-safe Layer 14 single-position injection hook with explicit scale.

    Applies at exact absolute position `target_pos`:
      h[0, target_pos] <- h + scale * clip(delta_h, max_ratio * ||h||_2)
    Supports both Pattern A (jittered training at t_trig) and Pattern B (training & eval at t_pivot
    with precomputed t_trig gate scale).
    """

    def __init__(
        self,
        model: nn.Module,
        layer_idx: int = LAYER,
        max_ratio: float = MAX_RATIO,
    ) -> None:
        self.model = model
        self.layer_idx = int(layer_idx)
        self.max_ratio = float(max_ratio)
        self.target_pos: Optional[int] = None
        self.delta_h: Optional[torch.Tensor] = None
        self.scale: float = 1.0
        self.enabled: bool = True
        self._offset: int = 0
        self._handle: Any = None
        self.fire_count: int = 0
        self.last_h_norm: Optional[float] = None
        self.last_clip_scale: Optional[float] = None

    def configure(self, target_pos: int, delta_h: torch.Tensor, scale: float = 1.0) -> None:
        self.target_pos = int(target_pos)
        self.delta_h = delta_h
        self.scale = float(scale)
        self.enabled = True
        self._offset = 0
        self.fire_count = 0
        self.last_h_norm = None
        self.last_clip_scale = None

    def disable(self) -> None:
        self.enabled = False
        self.target_pos = None

    def _hook_fn(self, module: nn.Module, args: Any, kwargs: Dict[str, Any], output: Any) -> Any:
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        seq_len = h.shape[1]

        pos_ids = kwargs.get("position_ids", None)
        if pos_ids is not None:
            offset = int(pos_ids[0, 0].item())
        else:
            offset = self._offset
            self._offset = offset + seq_len

        if not self.enabled or self.target_pos is None or self.delta_h is None:
            return output

        t_local = self.target_pos - offset
        if not (0 <= t_local < seq_len):
            return output

        h_vec = h[0, t_local]
        h_f = h_vec.float()
        d_f = self.delta_h.to(device=h.device, dtype=torch.float32)
        h_norm = h_f.norm(dim=-1, keepdim=True)
        d_norm = d_f.norm(dim=-1, keepdim=True)
        max_norm = self.max_ratio * h_norm
        clip_scale = torch.clamp(max_norm / (d_norm + 1e-8), max=1.0)
        upd = (h_f + self.scale * (d_f * clip_scale)).to(h.dtype)

        self.fire_count += 1
        self.last_h_norm = float(h_norm.detach().item())
        self.last_clip_scale = float(clip_scale.detach().item())

        mask = torch.zeros(h.shape[:2], dtype=torch.bool, device=h.device)
        mask[0, t_local] = True
        h_new = torch.where(mask.unsqueeze(-1), upd.view(1, 1, -1), h)
        return ((h_new,) + output[1:]) if is_tuple else h_new

    def attach(self) -> None:
        self.detach()
        self._handle = self.model.model.layers[self.layer_idx].register_forward_hook(
            self._hook_fn, with_kwargs=True
        )

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __enter__(self) -> "SinglePosScaledHook":
        self.attach()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.detach()
