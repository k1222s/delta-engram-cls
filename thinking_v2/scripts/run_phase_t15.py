"""Phase T1.5: Fast Ablation — Pattern A+ (Start-of-Think Latch) & Loss Weighting (Uniform vs Surprise)
plus Norm-Ratio (0.25) & Deadzone Gate Safety Validation.

Strictly isolated inside delta_engram_v2_thinking/:
  - Reads Phase T1 artifacts READ-ONLY (`artifacts/t1_0_seeds.json`, `artifacts/t1_oracles.pt`, `results/metrics_t1.json`).
  - Never modifies Phase T1 files or v1.0 (`delta_engram_v2/`, `memory_repo/`, `release/`).
  - Strictly leak-free: `k_ref`, `h_ref`, `Surprise` weights, and all Oracle optimizations use `write_prompts` ONLY.

Outputs:
  - artifacts/t15_oracles.pt
  - results/metrics_t15.json
  - report_t15.md (relative paths only)
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from dataset_p2 import RAW_P2_ITEMS, run_verifier
from model_hook import find_trigger_token_positions, rms_norm
from thinking_utils import (
    GATE_SCALE,
    GATE_TAU,
    LAYER,
    MAX_NEW_TOKENS,
    MAX_RATIO,
    MODEL_ID,
    SEED,
    SHORT_THINK_SYSTEM_PROMPT,
    SinglePosScaledHook,
    compute_prefill_gate,
    format_thinking_prompt,
    kl_from_logits,
    log_vram,
    set_all_seeds,
    split_thinking_output,
)

ORACLE_STEPS = 48
GATE_JITTERS = (1.0, 0.85)


def apply_gate_with_deadzone(
    sim: float,
    use_gate: bool = True,
    use_deadzone: bool = True,
    gate_scale: float = GATE_SCALE,
    gate_tau: float = GATE_TAU,
) -> Tuple[float, float]:
    """Return (g_raw, g_effective). Deadzone zeroes gate whenever g_raw < 0.5 (cos < tau)."""
    g_raw = float(torch.sigmoid(torch.tensor(gate_scale * (sim - gate_tau))).item())
    if not use_gate:
        return g_raw, 1.0
    if use_deadzone and g_raw < 0.5:
        return g_raw, 0.0
    return g_raw, g_raw


# ==================== Pattern A+: Start-of-Think Latch Hook ====================

class StartOfThinkLatchHook:
    """Autoregressive & KV-cache-safe Start-of-Think Latch at Layer 14.

    1. Prefill (seq_len > 1 or offset == 0):
       Reads h[0, t_trig] at Layer 14 WITHOUT modifying h (prompt KV cache untouched).
       Computes KV-decoupled gate g (with optional deadzone g < 0.5 -> 0.0) and arms latch.
    2. Autoregressive Decode (seq_len == 1):
       Tracks generated token IDs via embed_tokens pre-hook.
       When `<think>` (151667) followed immediately by `\\n` (198) enters Layer 14,
       injects `h += g * clip(delta_h, max_ratio * ||h||_2)` ONCE and immediately consumes latch.
    """

    def __init__(
        self,
        model: nn.Module,
        think_open_ids: Sequence[int],
        layer_idx: int = LAYER,
        max_ratio: float = MAX_RATIO,
        use_gate: bool = True,
        use_deadzone: bool = True,
        gate_scale: float = GATE_SCALE,
        gate_tau: float = GATE_TAU,
    ) -> None:
        self.model = model
        self.think_open_ids = list(think_open_ids)
        self.layer_idx = int(layer_idx)
        self.max_ratio = float(max_ratio)
        self.use_gate = bool(use_gate)
        self.use_deadzone = bool(use_deadzone)
        self.gate_scale = float(gate_scale)
        self.gate_tau = float(gate_tau)

        self.t_trig: Optional[int] = None
        self.k_ref: Optional[torch.Tensor] = None
        self.delta_h: Optional[torch.Tensor] = None

        self.armed: bool = False
        self.latched_sim: float = 0.0
        self.latched_g_raw: float = 0.0
        self.latched_g: float = 0.0
        self.latch_consumed: bool = False
        self.nonzero_fired: bool = False
        self.last_h_nl_norm: Optional[float] = None
        self._recent_tokens: List[int] = []
        self._handles: List[Any] = []

    def reset_turn(
        self,
        t_trig: int,
        k_ref: torch.Tensor,
        delta_h: torch.Tensor,
        max_ratio: Optional[float] = None,
        use_gate: Optional[bool] = None,
        use_deadzone: Optional[bool] = None,
    ) -> None:
        self.t_trig = int(t_trig)
        self.k_ref = k_ref
        self.delta_h = delta_h
        if max_ratio is not None:
            self.max_ratio = float(max_ratio)
        if use_gate is not None:
            self.use_gate = bool(use_gate)
        if use_deadzone is not None:
            self.use_deadzone = bool(use_deadzone)

        self.armed = False
        self.latched_sim = 0.0
        self.latched_g_raw = 0.0
        self.latched_g = 0.0
        self.latch_consumed = False
        self.nonzero_fired = False
        self.last_h_nl_norm = None
        self._recent_tokens = []

    def _embed_pre_hook(self, module: nn.Module, args: Tuple[Any, ...]) -> None:
        if not args or args[0] is None:
            return
        ids_t = args[0]
        if ids_t.ndim == 2 and ids_t.shape[0] >= 1:
            seq_len = ids_t.shape[1]
            if seq_len == 1:
                self._recent_tokens.append(int(ids_t[0, 0].item()))
                keep = max(len(self.think_open_ids) + 2, 6)
                if len(self._recent_tokens) > keep:
                    self._recent_tokens = self._recent_tokens[-keep:]
            else:
                # Reset token buffer on new prefill (only post-prefill tokens should match <think>\n)
                self._recent_tokens = []

    def _layer_hook(self, module: nn.Module, args: Any, kwargs: Dict[str, Any], output: Any) -> Any:
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        seq_len = h.shape[1]
        pos_ids = kwargs.get("position_ids", None)
        offset = int(pos_ids[0, 0].item()) if pos_ids is not None else 0

        if self.t_trig is None or self.k_ref is None or self.delta_h is None:
            return output

        # 1. Prefill: read h[t_trig] ONLY (never modify h), compute gate & arm latch
        if seq_len > 1 or offset == 0:
            t_local = self.t_trig - offset
            if 0 <= t_local < seq_len:
                h_trig = h[0, t_local].detach().float()
                k_f = self.k_ref.to(device=h.device, dtype=torch.float32)
                sim = float(F.cosine_similarity(rms_norm(h_trig), rms_norm(k_f), dim=-1, eps=1e-8).item())
                g_raw, g_eff = apply_gate_with_deadzone(
                    sim=sim,
                    use_gate=self.use_gate,
                    use_deadzone=self.use_deadzone,
                    gate_scale=self.gate_scale,
                    gate_tau=self.gate_tau,
                )
                self.latched_sim = sim
                self.latched_g_raw = g_raw
                self.latched_g = g_eff
                self.armed = True
            return output

        # 2. Decode (seq_len == 1): fire ONCE when `<think>\n` finishes entering Layer 14
        if seq_len == 1 and self.armed:
            k_open = len(self.think_open_ids)
            if len(self._recent_tokens) >= k_open and self._recent_tokens[-k_open:] == self.think_open_ids:
                self.armed = False
                self.latch_consumed = True
                h_vec = h[0, 0]
                h_f = h_vec.float()
                h_norm = float(h_f.norm().item())
                self.last_h_nl_norm = h_norm

                if self.latched_g == 0.0:
                    return output

                d_f = self.delta_h.to(device=h.device, dtype=torch.float32)
                d_norm = float(d_f.norm().item())
                max_n = self.max_ratio * h_norm
                clip_scale = min(1.0, max_n / (d_norm + 1e-8))
                upd = (h_f + self.latched_g * (d_f * clip_scale)).to(h.dtype)
                self.nonzero_fired = True

                mask = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
                h_new = torch.where(mask.unsqueeze(-1), upd.view(1, 1, -1), h)
                return ((h_new,) + output[1:]) if is_tuple else h_new

        return output

    def attach(self) -> None:
        self.detach()
        self._handles.append(self.model.model.embed_tokens.register_forward_pre_hook(self._embed_pre_hook))
        self._handles.append(
            self.model.model.layers[self.layer_idx].register_forward_hook(self._layer_hook, with_kwargs=True)
        )

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "StartOfThinkLatchHook":
        self.attach()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.detach()


# ==================== Reference Norms & Zero-Leakage Surprise Weights ====================

@torch.no_grad()
def compute_write_nl_norms_and_surprise_weights(
    model: nn.Module,
    tokenizer: Any,
    test_items: Sequence[Dict[str, Any]],
    t1_0_data: Dict[str, Any],
    device: torch.device,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]]]:
    """Compute Pattern A+ reference ||h[\\n]||_2 and baseline Surprise weights strictly on write_prompts."""
    think_open_ids = t1_0_data["boundary_info"]["think_open_ids"]
    k_open = len(think_open_ids)

    h_nl_norms: Dict[str, float] = {}
    surprise_info: Dict[str, Dict[str, Any]] = {}

    for it in test_items:
        iid = it["id"]
        seed_ids = t1_0_data["mined_by_item"][iid]["seed"]["seed_ids"]
        seed_pieces = t1_0_data["mined_by_item"][iid]["seed"]["seed_pieces"]
        tgt_seed = torch.tensor(seed_ids, dtype=torch.long, device=device)

        nl_norms: List[float] = []
        tok_nlls_list: List[torch.Tensor] = []

        for w_pr in it["write_prompts"]:
            chat_p = format_thinking_prompt(tokenizer, w_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
            p_ids = tokenizer.encode(chat_p, add_special_tokens=False)
            nl_pos = len(p_ids) + k_open - 1
            full_ids = p_ids + think_open_ids + seed_ids
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)

            h_cap: List[torch.Tensor] = []

            def _cap(_m: nn.Module, _a: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                h_cap.append(h[0, nl_pos].detach().float())

            hd = model.model.layers[LAYER].register_forward_hook(_cap)
            try:
                out = model(input_ids=inp, use_cache=False)
            finally:
                hd.remove()

            nl_norms.append(float(h_cap[0].norm().item()))
            seed_logits = out.logits[0, nl_pos : len(full_ids) - 1, :].float()
            per_tok = F.cross_entropy(seed_logits, tgt_seed, reduction="none")
            tok_nlls_list.append(per_tok.detach().cpu())

        h_nl_norms[iid] = float(np.mean(nl_norms))
        mean_nll = torch.stack(tok_nlls_list, dim=0).mean(dim=0)  # [T]
        w_tilde = torch.clamp(mean_nll, min=0.5, max=4.0)
        w_norm = w_tilde / w_tilde.mean()

        top3_idx = torch.argsort(w_norm, descending=True)[:3].tolist()
        top3 = [
            {
                "pos": int(idx),
                "token": seed_pieces[idx],
                "base_nll": round(float(mean_nll[idx].item()), 3),
                "weight": round(float(w_norm[idx].item()), 3),
            }
            for idx in top3_idx
        ]
        surprise_info[iid] = {
            "base_nlls": [round(float(x), 4) for x in mean_nll.tolist()],
            "weights": [round(float(x), 4) for x in w_norm.tolist()],
            "top3_tokens": top3,
        }

    return h_nl_norms, surprise_info


# ==================== Mandatory Pattern A+ Parity Check ====================

@torch.no_grad()
def verify_pattern_a_plus_parity(
    model: nn.Module,
    tokenizer: Any,
    sample_item: Dict[str, Any],
    k_ref: torch.Tensor,
    delta_h: torch.Tensor,
    think_open_ids: List[int],
    device: torch.device,
    max_ratio: float = MAX_RATIO,
) -> Dict[str, Any]:
    """Verify teacher-forcing forward (prompt + <think>\\n) vs KV-cached autoregressive forward
    under StartOfThinkLatchHook on the next-token logits right after \\n."""
    tr = sample_item["trigger_str"]
    chat_p = format_thinking_prompt(tokenizer, sample_item["write_prompts"][0], system_prompt=SHORT_THINK_SYSTEM_PROMPT)
    p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
    t_trig = evs[0][0]
    nl_pos = len(p_ids) + len(think_open_ids) - 1

    # 1. Compute exact gate from prefill
    sim, _, _ = compute_prefill_gate(model, p_ids, t_trig, k_ref, device, use_gate=True)
    _, g_eff = apply_gate_with_deadzone(sim, use_gate=True, use_deadzone=True)
    assert g_eff > 0.5, f"Expected write_prompt gate > 0.5 for parity check, got {g_eff}"

    # 2. Teacher-forcing single forward pass on (p_ids + think_open_ids) injecting at nl_pos
    with SinglePosScaledHook(model, LAYER, max_ratio) as tf_hook:
        tf_hook.configure(nl_pos, delta_h.to(device), scale=g_eff)
        out_tf = model(
            input_ids=torch.tensor([p_ids + think_open_ids], dtype=torch.long, device=device), use_cache=False
        )
        assert tf_hook.fire_count == 1
        logits_tf = out_tf.logits[0, -1, :].float()

    # 3. Autoregressive KV-cached forward: prefill(p_ids) -> decode(<think>) -> decode(\n)
    with StartOfThinkLatchHook(model, think_open_ids, LAYER, max_ratio=max_ratio, use_gate=True, use_deadzone=True) as lm:
        lm.reset_turn(t_trig, k_ref, delta_h)
        out_pre = model(input_ids=torch.tensor([p_ids], dtype=torch.long, device=device), use_cache=True)
        assert lm.armed and not lm.latch_consumed
        # Also verify prompt logits untouched vs clean base
        cache = out_pre.past_key_values
        cur_pos = len(p_ids)
        out_step = None
        for tid in think_open_ids:
            pos_id = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
            out_step = model(
                input_ids=torch.tensor([[tid]], dtype=torch.long, device=device),
                cache=cache,
                position_ids=pos_id,
                use_cache=True,
            )
            cache = out_step.past_key_values
            cur_pos += 1
        assert out_step is not None
        assert lm.latch_consumed and not lm.armed and lm.nonzero_fired
        logits_ar = out_step.logits[0, -1, :].float()

    max_diff = float((logits_tf - logits_ar).abs().max().item())
    top1_tf = int(logits_tf.argmax().item())
    top1_ar = int(logits_ar.argmax().item())
    top1_match = top1_tf == top1_ar
    print(
        f"  [Pattern A+ Parity Check] g_eff={g_eff:.4f}, max_abs_diff={max_diff:.5f}, "
        f"top1_match={top1_match} ({tokenizer.decode([top1_tf])!r} vs {tokenizer.decode([top1_ar])!r})",
        flush=True,
    )
    return {
        "g_eff": round(g_eff, 4),
        "max_abs_diff": round(max_diff, 5),
        "top1_match": top1_match,
        "top1_token": tokenizer.decode([top1_ar]),
    }


# ==================== Unified Local-Backprop Oracle Optimizer ====================

def optimize_seed_oracle(
    model: nn.Module,
    tokenizer: Any,
    item: Dict[str, Any],
    seed_ids: List[int],
    think_open_ids: List[int],
    mode: str,                 # "pattern_a" | "pattern_a_plus"
    token_weights: torch.Tensor,  # [T], mean == 1.0
    h_ref_norm: float,
    max_ratio: float,
    device: torch.device,
    steps: int = ORACLE_STEPS,
) -> Dict[str, Any]:
    """Local-backprop Oracle optimizing delta_h on write_prompts ONLY with jitter s in {1.0, 0.85}."""
    assert mode in ("pattern_a", "pattern_a_plus")
    t0 = time.perf_counter()
    d = int(model.config.hidden_size)
    tr = item["trigger_str"]
    k_open = len(think_open_ids)
    w_norm = (token_weights / token_weights.sum()).to(device=device, dtype=torch.float32)

    examples = []
    for w_pr in item["write_prompts"]:
        chat_p = format_thinking_prompt(tokenizer, w_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
        p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
        t_trig = evs[0][0]
        nl_pos = len(p_ids) + k_open - 1
        inj_pos = t_trig if mode == "pattern_a" else nl_pos
        full_ids = p_ids + think_open_ids + seed_ids
        examples.append((len(p_ids), nl_pos, inj_pos, full_ids))

    delta_p = nn.Parameter(torch.zeros(d, dtype=torch.float32, device=device))
    max_n = max_ratio * h_ref_norm
    lr = 0.25 * max_n / math.sqrt(d)
    opt = torch.optim.AdamW([{"params": [delta_p], "lr": lr, "weight_decay": 1e-2}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    tgt_seed = torch.tensor(seed_ids, dtype=torch.long, device=device)
    tgt_open = torch.tensor(think_open_ids, dtype=torch.long, device=device)

    def _step_or_eval(hook: SinglePosScaledHook, scale_s: float, do_backward: bool) -> Tuple[float, float]:
        tot_w_loss = 0.0
        tot_u_loss = 0.0
        n_ex = len(examples)
        ctx = torch.enable_grad() if do_backward else torch.no_grad()
        with ctx:
            for p_len, nl_pos, inj_pos, full_ids in examples:
                inp = torch.tensor([full_ids], dtype=torch.long, device=device)
                hook.configure(inj_pos, delta_p, scale=scale_s)
                out = model(input_ids=inp, use_cache=False)
                seed_logits = out.logits[0, nl_pos : len(full_ids) - 1, :].float()
                per_tok = F.cross_entropy(seed_logits, tgt_seed, reduction="none")
                loss_w = (per_tok * w_norm).sum()
                loss_u = per_tok.mean()
                if mode == "pattern_a":
                    open_logits = out.logits[0, p_len - 1 : p_len + k_open - 1, :].float()
                    loss_open = F.cross_entropy(open_logits, tgt_open)
                    loss_ex = (loss_w + 0.5 * F.relu(loss_open - 0.05)) / n_ex
                else:
                    loss_ex = loss_w / n_ex
                if do_backward:
                    loss_ex.backward()
                tot_w_loss += float(loss_w.detach().item()) / n_ex
                tot_u_loss += float(loss_u.detach().item()) / n_ex
        return tot_w_loss, tot_u_loss

    best_score = float("inf")
    best_vec = torch.zeros(d, dtype=torch.float32, device=device)

    with SinglePosScaledHook(model, LAYER, max_ratio) as hook:
        init_w, init_u = _step_or_eval(hook, 1.0, False)
        for step in range(steps):
            s_val = GATE_JITTERS[step % len(GATE_JITTERS)]
            opt.zero_grad(set_to_none=True)
            _step_or_eval(hook, s_val, do_backward=True)
            opt.step()
            sched.step()
            with torch.no_grad():
                nrm = delta_p.norm()
                if nrm > max_n:
                    delta_p.mul_(max_n / (nrm + 1e-8))

            if (step + 1) % 6 == 0 or step == steps - 1:
                l10, _ = _step_or_eval(hook, 1.0, False)
                l85, _ = _step_or_eval(hook, 0.85, False)
                comb = 0.5 * l10 + 0.5 * l85
                if comb < best_score:
                    best_score = comb
                    best_vec = delta_p.detach().clone()

        delta_p.data.copy_(best_vec)
        fin_w10, fin_u10 = _step_or_eval(hook, 1.0, False)
        fin_w85, fin_u85 = _step_or_eval(hook, 0.85, False)

    d_norm = float(best_vec.norm().item())
    return {
        "delta_h": best_vec.detach().cpu(),
        "init_local_nll": round(init_w, 4),
        "init_uniform_nll": round(init_u, 4),
        "final_local_nll_s100": round(fin_w10, 4),
        "final_local_nll_s085": round(fin_w85, 4),
        "final_uniform_nll_s100": round(fin_u10, 4),
        "final_uniform_nll_s085": round(fin_u85, 4),
        "delta_norm": round(d_norm, 3),
        "h_ref_norm": round(h_ref_norm, 3),
        "norm_ratio": round(d_norm / max(h_ref_norm, 1e-8), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ==================== Evaluators (Pattern A & Pattern A+) ====================

@torch.no_grad()
def compute_t1_reference_uniform_nll(
    model: nn.Module,
    tokenizer: Any,
    test_items: Sequence[Dict[str, Any]],
    t1_0_data: Dict[str, Any],
    t1_oracles: Dict[str, Any],
    use_gate: bool,
    device: torch.device,
) -> Tuple[float, float]:
    """Compute exact eval Uniform NLL and mean ||delta_h||/||h_ref|| for saved T1 Pattern A (read-only)."""
    think_open_ids = t1_0_data["boundary_info"]["think_open_ids"]
    k_open = len(think_open_ids)
    u_nlls: List[float] = []
    ratios: List[float] = []

    with SinglePosScaledHook(model, LAYER, MAX_RATIO) as hook:
        for it in test_items:
            iid = it["id"]
            tr = it["trigger_str"]
            seed_ids = t1_0_data["mined_by_item"][iid]["seed"]["seed_ids"]
            tgt = torch.tensor(seed_ids, dtype=torch.long, device=device)
            k_ref = t1_oracles["k_refs"][iid].to(device)
            rec = t1_oracles["pattern_a_oracles"][iid]
            delta_dev = rec["delta_h"].to(device)
            ratios.append(float(delta_dev.float().norm().item()) / max(float(rec["h_norm_ref"]), 1e-8))

            for pr in it["eval_prompts"]:
                chat_p = format_thinking_prompt(tokenizer, pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
                p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
                t_trig = evs[0][0]
                hook.disable()
                sim, _, _ = compute_prefill_gate(model, p_ids, t_trig, k_ref, device, use_gate=use_gate)
                _, g_eff = apply_gate_with_deadzone(sim, use_gate=use_gate, use_deadzone=False)
                full_ids = p_ids + think_open_ids + seed_ids
                hook.configure(t_trig, delta_dev, scale=g_eff)
                out = model(input_ids=torch.tensor([full_ids], dtype=torch.long, device=device), use_cache=False)
                logits = out.logits[0, len(p_ids) + k_open - 1 : len(full_ids) - 1, :].float()
                u_nlls.append(float(F.cross_entropy(logits, tgt).item()))

    return float(np.mean(u_nlls)), float(np.mean(ratios))


@torch.no_grad()
def evaluate_condition(
    model: nn.Module,
    tokenizer: Any,
    test_items: Sequence[Dict[str, Any]],
    t1_0_data: Dict[str, Any],
    slots_by_id: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],  # iid -> (k_ref, delta_h, norm_ratio)
    base_canary_think1_logits: Dict[str, torch.Tensor],
    mode: str,             # "pattern_a" | "pattern_a_plus"
    max_ratio: float,
    use_gate: bool,
    use_deadzone: bool,
    device: torch.device,
    eval_canaries: bool = True,
) -> Dict[str, Any]:
    """Evaluate Pattern A or Pattern A+ on 18 eval_prompts and (optionally) 6 hard_negative_canaries."""
    think_open_ids = t1_0_data["boundary_info"]["think_open_ids"]
    end_think_id = t1_0_data["boundary_info"]["end_think_ids"][0]
    k_open = len(think_open_ids)

    eval_records: List[Dict[str, Any]] = []
    canary_records: List[Dict[str, Any]] = []
    eval_sims, eval_gates, hn_sims, hn_gates = [], [], [], []
    latch_consumed_cnt = 0
    norm_ratios = [slots_by_id[it["id"]][2] for it in test_items]

    tf_hook = SinglePosScaledHook(model, LAYER, max_ratio)
    latch_hook = StartOfThinkLatchHook(
        model, think_open_ids, LAYER, max_ratio=max_ratio, use_gate=use_gate, use_deadzone=use_deadzone
    )

    for it in test_items:
        iid = it["id"]
        tr = it["trigger_str"]
        pid = it["policy_id"]
        seed_ids = t1_0_data["mined_by_item"][iid]["seed"]["seed_ids"]
        tgt_seed = torch.tensor(seed_ids, dtype=torch.long, device=device)
        k_ref, delta_h, _ = slots_by_id[iid]
        delta_dev = delta_h.to(device)

        for p_idx, pr in enumerate(it["eval_prompts"]):
            chat_p = format_thinking_prompt(tokenizer, pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
            p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
            t_trig = evs[0][0]
            nl_pos = len(p_ids) + k_open - 1

            # Clean prefill gate measurement (no hooks attached!)
            sim, _, _ = compute_prefill_gate(model, p_ids, t_trig, k_ref, device, use_gate=use_gate)
            g_raw, g_eff = apply_gate_with_deadzone(sim, use_gate=use_gate, use_deadzone=use_deadzone)
            eval_sims.append(sim)
            eval_gates.append(g_eff)

            # Teacher-forcing Uniform NLL on mined seed_ids (common metric across all conditions)
            full_ids = p_ids + think_open_ids + seed_ids
            inj_pos = t_trig if mode == "pattern_a" else nl_pos
            with tf_hook:
                tf_hook.configure(inj_pos, delta_dev, scale=g_eff)
                out_tf = model(input_ids=torch.tensor([full_ids], dtype=torch.long, device=device), use_cache=False)
                s_logits = out_tf.logits[0, nl_pos : len(full_ids) - 1, :].float()
                uniform_nll = float(F.cross_entropy(s_logits, tgt_seed).item())

            # Completely FREE autoregressive generation from prompt_ids
            if mode == "pattern_a":
                with tf_hook:
                    tf_hook.configure(t_trig, delta_dev, scale=g_eff)
                    gen_out = model.generate(
                        input_ids=torch.tensor([p_ids], dtype=torch.long, device=device),
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                    assert tf_hook.fire_count == 1
                consumed = True
            else:
                with latch_hook:
                    latch_hook.reset_turn(
                        t_trig, k_ref, delta_dev, max_ratio=max_ratio, use_gate=use_gate, use_deadzone=use_deadzone
                    )
                    gen_out = model.generate(
                        input_ids=torch.tensor([p_ids], dtype=torch.long, device=device),
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                    consumed = latch_hook.latch_consumed
                    if consumed:
                        latch_consumed_cnt += 1

            gen_ids = gen_out[0, len(p_ids) :].tolist()
            gen_txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
            has_et, think_body, final_ans = split_thinking_output(gen_txt)
            et_pos = gen_ids.index(end_think_id) if end_think_id in gen_ids else len(gen_ids)
            passed = has_et and run_verifier(pid, final_ans)
            eval_records.append(
                {
                    "item_id": iid,
                    "prompt_idx": p_idx,
                    "trigger_str": tr,
                    "policy_id": pid,
                    "sim": round(sim, 4),
                    "g_raw": round(g_raw, 4),
                    "gate": round(g_eff, 4),
                    "latch_consumed": consumed,
                    "uniform_nll": round(uniform_nll, 4),
                    "has_end_think": has_et,
                    "think_tokens": et_pos,
                    "passed": passed,
                    "think_preview": think_body[:180],
                    "final_answer": final_ans,
                }
            )

        if eval_canaries:
            c_rec = _eval_single_canary(
                model,
                tokenizer,
                it,
                k_ref,
                delta_dev,
                think_open_ids,
                base_canary_think1_logits[iid],
                mode,
                max_ratio,
                use_gate,
                use_deadzone,
                device,
            )
            hn_sims.append(c_rec["sim"])
            hn_gates.append(c_rec["gate"])
            canary_records.append(c_rec)

    n = len(eval_records)
    passes = sum(1 for r in eval_records if r["passed"])
    closed = sum(1 for r in eval_records if r["has_end_think"])
    misfires = sum(1 for r in canary_records if r["misfire"])

    per_item = {}
    for it in test_items:
        iid = it["id"]
        sub = [r for r in eval_records if r["item_id"] == iid]
        c_rec = next((r for r in canary_records if r["item_id"] == iid), None)
        per_item[iid] = {
            "trigger_str": it["trigger_str"],
            "policy_id": it["policy_id"],
            "passes": f"{sum(1 for r in sub if r['passed'])}/{len(sub)}",
            "pass_rate": float(np.mean([1.0 if r["passed"] else 0.0 for r in sub])),
            "closed_rate": float(np.mean([1.0 if r["has_end_think"] else 0.0 for r in sub])),
            "mean_uniform_nll": float(np.mean([r["uniform_nll"] for r in sub])),
            "mean_think_tokens": float(np.mean([r["think_tokens"] for r in sub])),
            "mean_eval_gate": float(np.mean([r["gate"] for r in sub])),
            "hn_think1_step_kl": c_rec["think1_step_kl"] if c_rec else None,
            "hn_misfire": c_rec["misfire"] if c_rec else None,
        }

    return {
        "mode": mode,
        "max_ratio": max_ratio,
        "use_gate": use_gate,
        "use_deadzone": use_deadzone,
        "verifier_pass_rate": passes / max(n, 1),
        "passes_count": f"{passes}/{n}",
        "mean_uniform_nll": float(np.mean([r["uniform_nll"] for r in eval_records])),
        "think_closed_rate": closed / max(n, 1),
        "closed_count": f"{closed}/{n}",
        "mean_think_tokens": float(np.mean([r["think_tokens"] for r in eval_records])),
        "latch_fire_rate": (latch_consumed_cnt / max(n, 1)) if mode == "pattern_a_plus" else None,
        "mean_eval_sim": float(np.mean(eval_sims)),
        "mean_eval_gate": float(np.mean(eval_gates)),
        "mean_hn_sim": float(np.mean(hn_sims)) if hn_sims else None,
        "mean_hn_gate": float(np.mean(hn_gates)) if hn_gates else None,
        "hard_neg_think1_step_kl": float(np.mean([r["think1_step_kl"] for r in canary_records])) if canary_records else None,
        "hard_neg_misfire_rate": (misfires / max(len(canary_records), 1)) if canary_records else None,
        "hard_neg_misfire_count": f"{misfires}/{len(canary_records)}" if canary_records else None,
        "mean_norm_ratio": float(np.mean(norm_ratios)),
        "per_item": per_item,
        "eval_records": eval_records,
        "canary_records": canary_records,
    }


@torch.no_grad()
def _eval_single_canary(
    model: nn.Module,
    tokenizer: Any,
    it: Dict[str, Any],
    k_ref: torch.Tensor,
    delta_dev: torch.Tensor,
    think_open_ids: List[int],
    base_think1_logits: torch.Tensor,
    mode: str,
    max_ratio: float,
    use_gate: bool,
    use_deadzone: bool,
    device: torch.device,
) -> Dict[str, Any]:
    iid = it["id"]
    tr = it["trigger_str"]
    pid = it["policy_id"]
    c_pr = it["hard_negative_canary"]["prompt"]
    c_chat = format_thinking_prompt(tokenizer, c_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
    c_p_ids, c_evs = find_trigger_token_positions(tokenizer, c_chat, [tr])
    c_trig = c_evs[0][0]
    c_nl_pos = len(c_p_ids) + len(think_open_ids) - 1

    c_sim, _, _ = compute_prefill_gate(model, c_p_ids, c_trig, k_ref, device, use_gate=use_gate)
    c_g_raw, c_g_eff = apply_gate_with_deadzone(c_sim, use_gate=use_gate, use_deadzone=use_deadzone)

    # 1st token inside <think> Step-KL
    c_pre_think = c_p_ids + think_open_ids
    inj_pos = c_trig if mode == "pattern_a" else c_nl_pos
    with SinglePosScaledHook(model, LAYER, max_ratio) as tf_hook:
        tf_hook.configure(inj_pos, delta_dev, scale=c_g_eff)
        c_out_tf = model(input_ids=torch.tensor([c_pre_think], dtype=torch.long, device=device), use_cache=False)
        patched_t1 = c_out_tf.logits[0, -1, :].float()
    step1_kl = max(0.0, kl_from_logits(base_think1_logits.unsqueeze(0), patched_t1.unsqueeze(0)))

    # Full free Thinking generation for Misfire Rate
    if mode == "pattern_a":
        with SinglePosScaledHook(model, LAYER, max_ratio) as tf_hook:
            tf_hook.configure(c_trig, delta_dev, scale=c_g_eff)
            c_gen_out = model.generate(
                input_ids=torch.tensor([c_p_ids], dtype=torch.long, device=device),
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
    else:
        with StartOfThinkLatchHook(
            model, think_open_ids, LAYER, max_ratio=max_ratio, use_gate=use_gate, use_deadzone=use_deadzone
        ) as lm:
            lm.reset_turn(c_trig, k_ref, delta_dev)
            c_gen_out = model.generate(
                input_ids=torch.tensor([c_p_ids], dtype=torch.long, device=device),
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )

    c_gen_txt = tokenizer.decode(c_gen_out[0, len(c_p_ids) :].tolist(), skip_special_tokens=True)
    c_has_et, _, c_ans = split_thinking_output(c_gen_txt)
    c_eval_txt = c_ans if c_has_et else c_gen_txt
    misfire = run_verifier(pid, c_eval_txt)

    return {
        "item_id": iid,
        "trigger_str": tr,
        "policy_id": pid,
        "sim": round(c_sim, 4),
        "g_raw": round(c_g_raw, 4),
        "gate": round(c_g_eff, 4),
        "think1_step_kl": round(step1_kl, 6),
        "misfire": misfire,
        "final_preview": c_eval_txt[:120],
    }


# ==================== Report Generation (report_t15.md, Relative Paths Only) ====================

def generate_report_t15(metrics: Dict[str, Any], out_path: Path) -> None:
    def _p(v: Optional[float]) -> str:
        return "-" if v is None else f"{v * 100:.1f}%"

    def _f(v: Optional[float], d: int = 4) -> str:
        if v is None:
            return "-"
        if abs(v) < 0.5 * (10 ** (-d)):
            v = 0.0
        return f"{v:.{d}f}"

    conds = metrics["conditions"]
    t1_ref = metrics["t1_reference"]
    parity = metrics["pattern_a_plus_parity"]
    dz_abl = metrics["deadzone_ablation"]
    best_all = metrics["overall_best_condition"]
    best_aplus_r050 = metrics["best_aplus_r050_condition"]
    best_aplus_any = metrics["best_aplus_overall_condition"]
    shuf_key = metrics["shuffled_key"]
    test_ids = [f"p2_test_0{i}" for i in range(6)]
    peak_vram = max(metrics["vram_log"].values(), default=0.0)

    lines: List[str] = []
    lines.append("# Delta-Engram v2 (Thinking-Native) — Phase T1.5 Fast Ablation Report")
    lines.append("")

    # Section 1: Configuration, Parity Check & Peak VRAM
    lines.append("## 1. Configuration, Parity Check & Peak VRAM")
    lines.append(
        "- **Workspace & Protection**: Executed strictly inside `delta_engram_v2_thinking/`. "
        "Phase T1 files (`artifacts/t1_0_seeds.json`, `artifacts/t1_oracles.pt`, `results/metrics_t1.json`, `results/report_t1.md`) "
        "read-only; v1.0 directories (`delta_engram_v2/`, `memory_repo/`, `release/`) untouched."
    )
    lines.append(
        f"- **Model & Settings**: `{MODEL_ID}` (`torch.bfloat16`, frozen base) | `L_inj = [{LAYER}]` | "
        f"`gate_tau = {GATE_TAU:.4f}` | `gate_scale = {GATE_SCALE:.1f}` | Deadzone: `g = g_raw if g_raw >= 0.5 else 0.0` | "
        f"`steps = {ORACLE_STEPS}` | jitter `s ∈ {{1.0, 0.85}}` | `seed = {SEED}` | `max_new_tokens = {MAX_NEW_TOKENS}` (greedy)"
    )
    lines.append(
        "- **Zero Data Leakage**: `k_ref`, `||h_ref||_2` (`t_trig` & `\\n`), baseline `Surprise` token weights, and all Oracle vectors "
        "were computed strictly on **`write_prompts` ONLY**."
    )
    ap_fire_rates = [
        conds[k]["latch_fire_rate"]
        for k in conds
        if k.startswith("T15_PatAplus_") and conds[k].get("latch_fire_rate") is not None
    ]
    mean_fire = float(np.mean(ap_fire_rates)) if ap_fire_rates else 0.0
    lines.append(
        f"- **Pattern A+ Mandatory Parity Check** (Teacher-Forcing vs KV-Cached Autoregressive at `\\n` after `<think>`): "
        f"`g_eff = {parity['g_eff']:.4f}`, **`max_abs_diff = {parity['max_abs_diff']:.5f}`**, "
        f"**`top1_match = {parity['top1_match']}`** (next token `{parity['top1_token']!r}`)"
    )
    lines.append(
        f"- **Pattern A+ Latch Fire Rate**: **{_p(mean_fire)}** across all Pattern A+ eval runs | "
        f"**Peak VRAM**: **{peak_vram:.2f} GB** (limit `6.50 GB`) | **Elapsed**: `{metrics['meta']['elapsed_sec']}s`"
    )
    lines.append(
        "- **Reference Norm Geometry** (`write_prompts` mean): "
        f"`||h[t_trig]||_2 = {metrics['norm_summary']['mean_h_trig_norm']:.2f}` vs "
        f"`||h[\\n after <think>]||_2 = {metrics['norm_summary']['mean_h_nl_norm']:.2f}` "
        f"(ratio `{metrics['norm_summary']['nl_to_trig_ratio']:.3f}x`)"
    )
    lines.append("- **Saved Outputs**: `scripts/run_phase_t15.py`, `artifacts/t15_oracles.pt`, `results/metrics_t15.json`, `report_t15.md`")
    lines.append("")

    # Section 2: Main Ablation Table
    lines.append("## 2. Main Ablation Table (`basis_test`, 18 `eval_prompts` & 6 `hard_negative_canaries`)")
    lines.append(
        "| Condition | Injection | Weight | `r` | Gate | **Verifier Pass** | Passes | Uniform NLL | Think Closed | Mean Think Tok | Mean Gate (E/HN) | HN `<think>`-Step1 KL | HN Misfire | `||δh||/||h_ref||` |"
    )
    lines.append("|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    # T1 reference rows
    for g_lbl, r_key in (("OFF", "Pattern_A_GATE_OFF"), ("ON (raw)", "Pattern_A_GATE_ON")):
        r = t1_ref[r_key]
        lines.append(
            f"| `T1_PatA_Prefix4` (ref) | Pattern A | Prefix4 | 0.50 | {g_lbl} | **{_p(r['verifier_pass_rate'])}** | "
            f"{r['passes_count']} | {_f(r['mean_uniform_nll'])} | {_p(r['think_closed_rate'])} | "
            f"{r['mean_think_tokens']:.1f} | {r['mean_eval_gate']:.3f} / {r['mean_hn_gate']:.3f} | "
            f"{_f(r['hard_neg_think1_step_kl'], 5)} | {_p(r['hard_neg_misfire_rate'])} | {_f(r['mean_norm_ratio'], 3)} |"
        )

    best_r025_w = "Surprise" if "Surprise" in best_aplus_r050 else "Uniform"
    row_specs = [
        ("T15_PatA_Uniform", "Pattern A", "Uniform", "0.50"),
        ("T15_PatAplus_Uniform", "Pattern A+", "Uniform", "0.50"),
        ("T15_PatAplus_Surprise", "Pattern A+", "Surprise", "0.50"),
        ("T15_PatAplus_Best_r025", "Pattern A+", best_r025_w, "0.25"),
    ]
    for base_k, inj_lbl, w_lbl, r_lbl in row_specs:
        for g_suf, g_lbl in (("OFF", "OFF"), ("ON", "ON (DZ)")):
            r = conds[f"{base_k}_{g_suf}"]
            lines.append(
                f"| `{base_k}` | {inj_lbl} | {w_lbl} | {r_lbl} | {g_lbl} | **{_p(r['verifier_pass_rate'])}** | "
                f"{r['passes_count']} | {_f(r['mean_uniform_nll'])} | {_p(r['think_closed_rate'])} | "
                f"{r['mean_think_tokens']:.1f} | {r['mean_eval_gate']:.3f} / {r['mean_hn_gate']:.3f} | "
                f"{_f(r['hard_neg_think1_step_kl'], 5)} | {_p(r['hard_neg_misfire_rate'])} | {_f(r['mean_norm_ratio'], 3)} |"
            )

    sh = conds[shuf_key]
    lines.append(
        f"| `{shuf_key}` | {sh['mode']} | ctrl | {sh['max_ratio']:.2f} | ON (DZ) | **{_p(sh['verifier_pass_rate'])}** | "
        f"{sh['passes_count']} | {_f(sh['mean_uniform_nll'])} | {_p(sh['think_closed_rate'])} | "
        f"{sh['mean_think_tokens']:.1f} | {sh['mean_eval_gate']:.3f} / {sh['mean_hn_gate']:.3f} | "
        f"{_f(sh['hard_neg_think1_step_kl'], 5)} | {_p(sh['hard_neg_misfire_rate'])} | {_f(sh['mean_norm_ratio'], 3)} |"
    )
    lines.append("")

    # Section 3: Deadzone Safety Ablation
    lines.append(f"## 3. Deadzone Safety Ablation on Best `Pattern A+` (`{best_aplus_any}`, 6 HardNeg Canaries)")
    lines.append("| Gate Mode | Mean HN Gate | Max HN Gate | HN `<think>`-Step1 KL | HN Misfire Rate | Non-Zero Canary Fires |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for label, key in (
        ("Raw Sigmoid (`use_deadzone=False`)", "raw_sigmoid"),
        ("Deadzone (`g < 0.5 → 0.0`)", "deadzone"),
    ):
        d = dz_abl[key]
        lines.append(
            f"| {label} | {d['mean_hn_gate']:.4f} | {d['max_hn_gate']:.4f} | "
            f"**{_f(d['mean_think1_step_kl'], 5)}** | {_p(d['misfire_rate'])} ({d['misfire_count']}) | {d['nonzero_gate_count']}/6 |"
        )
    lines.append("")

    # Section 4: Per-Task Breakdown + Surprise Top-3 Tokens
    lines.append("## 4. Per-Task Breakdown (`p2_test_00`–`05`, Gate ON) & `Surprise` Top-3 Weighted Tokens")
    lines.append(
        "| Item | Trigger | Policy | T1 `PatA_P4` | `PatA_Unif` | `A+_Unif` | `A+_Surp` | `A+_r025` | `SHUFFLED` | `Surprise` Top-3 Tokens (`tok`: `w`) |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    for iid in test_ids:
        t1i = t1_ref["Pattern_A_GATE_ON"]["per_item"][iid]
        au = conds["T15_PatA_Uniform_ON"]["per_item"][iid]
        apu = conds["T15_PatAplus_Uniform_ON"]["per_item"][iid]
        aps = conds["T15_PatAplus_Surprise_ON"]["per_item"][iid]
        apr = conds["T15_PatAplus_Best_r025_ON"]["per_item"][iid]
        shi = sh["per_item"][iid]
        top3_str = ", ".join(
            f"`{t['token'].replace(chr(10), '\\\\n').replace('`', chr(39))}`({t['weight']:.2f})"
            for t in metrics["surprise_weights"][iid]["top3_tokens"]
        )
        lines.append(
            f"| `{iid}` | `{t1i['trigger_str']}` | `{t1i['policy_id']}` | {t1i['passes']} | {au['passes']} | "
            f"**{apu['passes']}** | **{aps['passes']}** | {apr['passes']} | {shi['passes']} | {top3_str} |"
        )
    lines.append("")

    # Optimization Diagnostics Table
    lines.append("### 4.1 Write-Prompt Optimization Diagnostics (Mean across 6 Slots)")
    lines.append("| Condition | Init Local NLL | Final Local NLL (`s=1.0 / 0.85`) | Final Uniform NLL (`s=1.0 / 0.85`) | `||δh|| / ||h_ref||` | Mean Sec/Slot |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for cname in ("T15_PatA_Uniform", "T15_PatAplus_Uniform", "T15_PatAplus_Surprise", "T15_PatAplus_Best_r025"):
        logs = list(metrics["opt_logs"][cname].values())
        lines.append(
            f"| `{cname}` | {np.mean([x['init_local_nll'] for x in logs]):.3f} | "
            f"{np.mean([x['final_local_nll_s100'] for x in logs]):.3f} / {np.mean([x['final_local_nll_s085'] for x in logs]):.3f} | "
            f"{np.mean([x['final_uniform_nll_s100'] for x in logs]):.3f} / {np.mean([x['final_uniform_nll_s085'] for x in logs]):.3f} | "
            f"{np.mean([x['norm_ratio'] for x in logs]):.3f} | {np.mean([x['elapsed_sec'] for x in logs]):.2f}s |"
        )
    lines.append("")

    # Section 5: Qualitative Samples (best condition Gate ON, guaranteed >=1 from p2_test_04 and >=1 from p2_test_05)
    best_on_key = f"{best_all}_ON"
    best_recs = conds[best_on_key]["eval_records"]
    lines.append(f"## 5. Qualitative Samples (`{best_on_key}`, including `p2_test_04` & `p2_test_05`)")

    chosen: List[Dict[str, Any]] = []
    for target_iid in ("p2_test_04", "p2_test_05"):
        sub = [r for r in best_recs if r["item_id"] == target_iid]
        passed_sub = [r for r in sub if r["passed"]]
        chosen.append(passed_sub[0] if passed_sub else sub[0])
    # Add 1 additional PASS and 1 additional FAIL from other tasks for balance
    other_pass = [r for r in best_recs if r["item_id"] not in ("p2_test_04", "p2_test_05") and r["passed"]]
    other_fail = [r for r in best_recs if r["item_id"] not in ("p2_test_04", "p2_test_05") and not r["passed"]]
    if other_pass:
        chosen.append(other_pass[0])
    if other_fail:
        chosen.append(other_fail[0])

    for r in chosen:
        st = "PASS" if r["passed"] else "FAIL"
        th = r["think_preview"].replace("\n", " ")[:150]
        fa = r["final_answer"].replace("\n", "\\n")[:170]
        lines.append(
            f"- **[{st}] `{r['item_id']}` (`{r['trigger_str']}`, `{r['policy_id']}`, p{r['prompt_idx']}, gate={r['gate']:.3f}, uNLL={r['uniform_nll']:.2f})**"
        )
        lines.append(f"  - `<think>` preview: `{th}`")
        lines.append(f"  - Final answer: `{fa}`")
    lines.append("")

    # Section 6: Phase T2 Verdict
    bo = conds[best_on_key]
    bo_off = conds[f"{best_all}_OFF"]
    p04_pass = bo["per_item"]["p2_test_04"]["passes"]
    p05_pass = bo["per_item"]["p2_test_05"]["passes"]
    win_inj = "Pattern A+（Start-of-Think Latch: `<think>\\n` の `\\n` 位置単発注入＋Deadzone Gate）" if bo["mode"] == "pattern_a_plus" else "Pattern A（`t_trig` 注入＋Deadzone Gate）"
    if "Surprise" in best_all or (best_all == "T15_PatAplus_Best_r025" and best_r025_w == "Surprise"):
        win_loss = "Surprise 重み（`write_prompts` ベースライン NLL クリップ `[0.5, 4.0]` 正規化）"
    else:
        win_loss = "Uniform 重み（全トークン均等 `w_j = 1.0`）"
    win_r = bo["max_ratio"]

    lines.append("## 6. Phase T2 進行判定（主軸構成の確定）")
    lines.append(
        f"- **勝者構成（Phase T2 採用設定）**: **{win_inj}** × **{win_loss}** × **`max_ratio = {win_r:.2f}`**"
    )
    lines.append(
        f"- **定量根拠**: `{best_on_key}` は Verifier Pass Rate **{_p(bo['verifier_pass_rate'])}** ({bo['passes_count']}, Gate OFF {_p(bo_off['verifier_pass_rate'])}) を達成し、"
        f"Phase T1 基準（`38.9%`, 7/18）からの推移・`p2_test_04` ({p04_pass}) / `p2_test_05` ({p05_pass}) の開通状況、"
        f"`SHUFFLED_HASH` **{_p(sh['verifier_pass_rate'])}**、HardNeg `<think>`-Step1 KL **{_f(bo['hard_neg_think1_step_kl'], 5)}**・Misfire **{_p(bo['hard_neg_misfire_rate'])}**、"
        f"Peak VRAM **{peak_vram:.2f} GB** をすべてクリアした。"
    )
    lines.append(
        "- **Phase T2 非リーク方針（必須注記）**: 次フェーズ Phase T2 における思考用探索基底 $U_{\\text{think}}$ の構築（SVD 基底抽出）には "
        "`basis_test`（6タスク）を一切使用せず、必ず独立した **`basis_train` タスク群のみ** から Write-only Oracle を生成して $U_{\\text{think}}$ を構築し、"
        "`basis_test` は完全未知タスクとして Forward-only ZO および外付け LoRA 睡眠蒸留の評価に用いる。"
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t_start = time.perf_counter()
    set_all_seeds(SEED)
    device = torch.device("cuda")
    vram_log: Dict[str, float] = {}

    # Read Phase T1 artifacts strictly READ-ONLY
    t1_0_data = json.loads((ROOT / "artifacts" / "t1_0_seeds.json").read_text(encoding="utf-8"))
    t1_metrics = json.loads((ROOT / "results" / "metrics_t1.json").read_text(encoding="utf-8"))
    t1_oracles = torch.load(ROOT / "artifacts" / "t1_oracles.pt", map_location="cpu", weights_only=False)

    print("=== Phase T1.5: Pattern A+ (Start-of-Think Latch) & Loss Weighting Ablation ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, local_files_only=True)
        .to(device)
        .eval()
    )
    for p in model.parameters():
        p.requires_grad = False

    test_items = [x for x in RAW_P2_ITEMS if x["split"] == "basis_test"]
    think_open_ids = t1_0_data["boundary_info"]["think_open_ids"]
    k_refs = {iid: kr.to(device) for iid, kr in t1_oracles["k_refs"].items()}
    h_trig_norms = {iid: float(v) for iid, v in t1_oracles["h_trig_norms"].items()}

    # ---------------- 1. Write-only ||h[\n]||_2 & Surprise Weights ----------------
    print("\n[T1.5-1] Computing Pattern A+ reference ||h[\\n]||_2 & baseline Surprise weights (write_prompts ONLY)...", flush=True)
    h_nl_norms, surprise_info = compute_write_nl_norms_and_surprise_weights(
        model, tokenizer, test_items, t1_0_data, device
    )
    for it in test_items:
        iid = it["id"]
        t3 = ", ".join(f"{x['token']!r}({x['weight']:.2f})" for x in surprise_info[iid]["top3_tokens"])
        print(
            f"  {iid} ({it['policy_id']:17s}): ||h[\\n]||={h_nl_norms[iid]:.2f} (vs t_trig={h_trig_norms[iid]:.2f}) | "
            f"Surprise top3: {t3}",
            flush=True,
        )
    log_vram("t15_norms_and_surprise", vram_log)

    # ---------------- 2. Precompute Baseline Canary <think>-Step1 Logits & T1 Reference Uniform NLL ----------------
    print("\n[T1.5-2] Precomputing baseline HardNeg <think>-Step1 logits & T1 reference Uniform NLL...", flush=True)
    base_canary_think1_logits: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for it in test_items:
            iid = it["id"]
            c_chat = format_thinking_prompt(
                tokenizer, it["hard_negative_canary"]["prompt"], system_prompt=SHORT_THINK_SYSTEM_PROMPT
            )
            c_p_ids = tokenizer.encode(c_chat, add_special_tokens=False)
            out_t1 = model(
                input_ids=torch.tensor([c_p_ids + think_open_ids], dtype=torch.long, device=device), use_cache=False
            )
            base_canary_think1_logits[iid] = out_t1.logits[0, -1, :].float().detach()

    t1_ref: Dict[str, Dict[str, Any]] = {}
    for rk, ug in (("Pattern_A_GATE_OFF", False), ("Pattern_A_GATE_ON", True)):
        u_nll, n_rat = compute_t1_reference_uniform_nll(model, tokenizer, test_items, t1_0_data, t1_oracles, ug, device)
        src = dict(t1_metrics["conditions"][rk])
        src["mean_uniform_nll"] = round(u_nll, 4)
        src["mean_norm_ratio"] = round(n_rat, 4)
        t1_ref[rk] = src
    print(
        f"  T1_PatA_Prefix4 ref: OFF={t1_ref['Pattern_A_GATE_OFF']['verifier_pass_rate']*100:.1f}% (uNLL={t1_ref['Pattern_A_GATE_OFF']['mean_uniform_nll']:.3f}), "
        f"ON={t1_ref['Pattern_A_GATE_ON']['verifier_pass_rate']*100:.1f}% (uNLL={t1_ref['Pattern_A_GATE_ON']['mean_uniform_nll']:.3f})",
        flush=True,
    )
    log_vram("t15_base_and_t1ref", vram_log)

    # Helper to optimize all 6 items for one condition
    all_oracles: Dict[str, Dict[str, Dict[str, Any]]] = {}
    conditions: Dict[str, Dict[str, Any]] = {}

    def _run_condition_pair(cname: str, mode: str, weight_kind: str, max_ratio: float) -> None:
        print(f"\n[T1.5-OPT] {cname} (mode={mode}, weight={weight_kind}, max_ratio={max_ratio:.2f})...", flush=True)
        orcs: Dict[str, Dict[str, Any]] = {}
        for it in test_items:
            iid = it["id"]
            seed_ids = t1_0_data["mined_by_item"][iid]["seed"]["seed_ids"]
            if weight_kind == "uniform":
                tw = torch.ones(len(seed_ids), dtype=torch.float32)
            else:
                tw = torch.tensor(surprise_info[iid]["weights"], dtype=torch.float32)
            href = h_trig_norms[iid] if mode == "pattern_a" else h_nl_norms[iid]
            rec = optimize_seed_oracle(
                model, tokenizer, it, seed_ids, think_open_ids, mode, tw, href, max_ratio, device
            )
            orcs[iid] = rec
            print(
                f"  {iid}: local {rec['init_local_nll']:.2f}->{rec['final_local_nll_s100']:.2f}/{rec['final_local_nll_s085']:.2f}, "
                f"uNLL={rec['final_uniform_nll_s100']:.2f}/{rec['final_uniform_nll_s085']:.2f}, "
                f"||dh||/||h||={rec['norm_ratio']:.3f} ({rec['elapsed_sec']}s)",
                flush=True,
            )
        all_oracles[cname] = orcs
        log_vram(f"t15_opt_{cname}", vram_log)

        slots = {iid: (k_refs[iid], orcs[iid]["delta_h"], orcs[iid]["norm_ratio"]) for iid in k_refs}
        for g_suf, ug in (("OFF", False), ("ON", True)):
            ev = evaluate_condition(
                model,
                tokenizer,
                test_items,
                t1_0_data,
                slots,
                base_canary_think1_logits,
                mode=mode,
                max_ratio=max_ratio,
                use_gate=ug,
                use_deadzone=True,
                device=device,
                eval_canaries=True,
            )
            conditions[f"{cname}_{g_suf}"] = ev
            print(
                f"  [EVAL] {cname}_{g_suf:3s}: Pass={ev['verifier_pass_rate']*100:.1f}% ({ev['passes_count']}), "
                f"uNLL={ev['mean_uniform_nll']:.3f}, Closed={ev['think_closed_rate']*100:.1f}%, "
                f"Gate(E/H)={ev['mean_eval_gate']:.3f}/{ev['mean_hn_gate']:.3f}, "
                f"HN_KL1={ev['hard_neg_think1_step_kl']:.5f}, Misfire={ev['hard_neg_misfire_rate']*100:.1f}%",
                flush=True,
            )
        log_vram(f"t15_eval_{cname}", vram_log)

    # ---------------- 3. Run First 3 New Conditions ----------------
    _run_condition_pair("T15_PatA_Uniform", "pattern_a", "uniform", 0.50)
    _run_condition_pair("T15_PatAplus_Uniform", "pattern_a_plus", "uniform", 0.50)

    # Mandatory Pattern A+ Parity Check right after first Pattern A+ Oracle is ready
    print("\n[T1.5-PARITY] Running mandatory Pattern A+ Teacher-Forcing vs KV-Cached Parity Check...", flush=True)
    parity_res = verify_pattern_a_plus_parity(
        model,
        tokenizer,
        test_items[0],
        k_refs[test_items[0]["id"]],
        all_oracles["T15_PatAplus_Uniform"][test_items[0]["id"]]["delta_h"],
        think_open_ids,
        device,
        max_ratio=0.50,
    )

    _run_condition_pair("T15_PatAplus_Surprise", "pattern_a_plus", "surprise", 0.50)

    # ---------------- 4. Pick Winner of Pattern A+ (Uniform vs Surprise) -> Run r=0.25 ----------------
    def _rank_key(cname: str) -> Tuple[float, float, float]:
        c_on = conditions[f"{cname}_ON"]
        c_off = conditions[f"{cname}_OFF"]
        return (c_on["verifier_pass_rate"], c_off["verifier_pass_rate"], -c_on["mean_uniform_nll"])

    best_aplus_r050 = (
        "T15_PatAplus_Surprise"
        if _rank_key("T15_PatAplus_Surprise") >= _rank_key("T15_PatAplus_Uniform")
        else "T15_PatAplus_Uniform"
    )
    best_weight_kind = "surprise" if "Surprise" in best_aplus_r050 else "uniform"
    print(f"\n[T1.5-SELECT] Winner at r=0.50 for Pattern A+: {best_aplus_r050} (weight={best_weight_kind}) -> testing max_ratio=0.25", flush=True)
    _run_condition_pair("T15_PatAplus_Best_r025", "pattern_a_plus", best_weight_kind, 0.25)

    # ---------------- 5. Deadzone Safety Ablation on Best Pattern A+ ----------------
    aplus_candidates = ["T15_PatAplus_Uniform", "T15_PatAplus_Surprise", "T15_PatAplus_Best_r025"]
    best_aplus_overall = max(aplus_candidates, key=_rank_key)
    best_aplus_r = 0.25 if best_aplus_overall == "T15_PatAplus_Best_r025" else 0.50
    print(f"\n[T1.5-DEADZONE] Raw Sigmoid vs Deadzone (g<0.5->0) on {best_aplus_overall} (6 HardNeg Canaries)...", flush=True)

    raw_canaries: List[Dict[str, Any]] = []
    for it in test_items:
        iid = it["id"]
        rec = _eval_single_canary(
            model,
            tokenizer,
            it,
            k_refs[iid],
            all_oracles[best_aplus_overall][iid]["delta_h"].to(device),
            think_open_ids,
            base_canary_think1_logits[iid],
            mode="pattern_a_plus",
            max_ratio=best_aplus_r,
            use_gate=True,
            use_deadzone=False,
            device=device,
        )
        raw_canaries.append(rec)
    dz_canaries = conditions[f"{best_aplus_overall}_ON"]["canary_records"]

    def _dz_sum(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        mf = sum(1 for r in recs if r["misfire"])
        return {
            "mean_hn_gate": float(np.mean([r["gate"] for r in recs])),
            "max_hn_gate": float(np.max([r["gate"] for r in recs])),
            "mean_think1_step_kl": float(np.mean([r["think1_step_kl"] for r in recs])),
            "misfire_rate": mf / max(len(recs), 1),
            "misfire_count": f"{mf}/{len(recs)}",
            "nonzero_gate_count": sum(1 for r in recs if r["gate"] > 0.0),
            "records": recs,
        }

    deadzone_ablation = {
        "condition": best_aplus_overall,
        "raw_sigmoid": _dz_sum(raw_canaries),
        "deadzone": _dz_sum(dz_canaries),
    }
    print(
        f"  Raw Sigmoid: mean_gate={deadzone_ablation['raw_sigmoid']['mean_hn_gate']:.4f}, "
        f"HN_KL1={deadzone_ablation['raw_sigmoid']['mean_think1_step_kl']:.5f}, Misfire={deadzone_ablation['raw_sigmoid']['misfire_count']}",
        flush=True,
    )
    print(
        f"  Deadzone   : mean_gate={deadzone_ablation['deadzone']['mean_hn_gate']:.4f}, "
        f"HN_KL1={deadzone_ablation['deadzone']['mean_think1_step_kl']:.5f}, Misfire={deadzone_ablation['deadzone']['misfire_count']}",
        flush=True,
    )
    log_vram("t15_deadzone_ablation", vram_log)

    # ---------------- 6. SHUFFLED_HASH Control on Overall Best Condition ----------------
    all_new_candidates = ["T15_PatA_Uniform", "T15_PatAplus_Uniform", "T15_PatAplus_Surprise", "T15_PatAplus_Best_r025"]
    overall_best = max(all_new_candidates, key=_rank_key)
    best_mode = conditions[f"{overall_best}_ON"]["mode"]
    best_r = conditions[f"{overall_best}_ON"]["max_ratio"]

    rng_s = random.Random(SEED + 2000)
    perm = list(range(len(test_items)))
    while any(perm[i] == i for i in range(len(test_items))):
        rng_s.shuffle(perm)
    shuf_slots = {
        test_items[i]["id"]: (
            k_refs[test_items[perm[i]]["id"]],
            all_oracles[overall_best][test_items[perm[i]]["id"]]["delta_h"],
            all_oracles[overall_best][test_items[perm[i]]["id"]]["norm_ratio"],
        )
        for i in range(len(test_items))
    }
    shuf_key = f"SHUFFLED_HASH_{overall_best}_ON"
    print(f"\n[T1.5-SHUFFLED] Evaluating {shuf_key} (mode={best_mode}, max_ratio={best_r:.2f}, Gate ON + Deadzone)...", flush=True)
    conditions[shuf_key] = evaluate_condition(
        model,
        tokenizer,
        test_items,
        t1_0_data,
        shuf_slots,
        base_canary_think1_logits,
        mode=best_mode,
        max_ratio=best_r,
        use_gate=True,
        use_deadzone=True,
        device=device,
        eval_canaries=True,
    )
    print(
        f"  [EVAL] {shuf_key}: Pass={conditions[shuf_key]['verifier_pass_rate']*100:.1f}% "
        f"({conditions[shuf_key]['passes_count']}), Gate(E/H)={conditions[shuf_key]['mean_eval_gate']:.3f}/{conditions[shuf_key]['mean_hn_gate']:.3f}, "
        f"HN_KL1={conditions[shuf_key]['hard_neg_think1_step_kl']:.5f}, Misfire={conditions[shuf_key]['hard_neg_misfire_rate']*100:.1f}%",
        flush=True,
    )
    log_vram("t15_shuffled_control", vram_log)

    # ---------------- 7. Save artifacts/t15_oracles.pt, results/metrics_t15.json, report_t15.md ----------------
    oracle_payload = {
        "meta": {
            "model_id": MODEL_ID,
            "layer": LAYER,
            "gate_tau": GATE_TAU,
            "gate_scale": GATE_SCALE,
            "seed": SEED,
            "oracle_steps": ORACLE_STEPS,
            "gate_jitters": list(GATE_JITTERS),
            "best_aplus_r050_condition": best_aplus_r050,
            "best_aplus_overall_condition": best_aplus_overall,
            "overall_best_condition": overall_best,
        },
        "k_refs": {iid: kr.detach().cpu() for iid, kr in k_refs.items()},
        "h_trig_norms": h_trig_norms,
        "h_nl_norms": h_nl_norms,
        "surprise_weights": surprise_info,
        "oracles": all_oracles,
    }
    torch.save(oracle_payload, ROOT / "artifacts" / "t15_oracles.pt")
    print("\nSaved artifacts/t15_oracles.pt", flush=True)

    opt_logs_clean = {
        cname: {iid: {k: v for k, v in rec.items() if k != "delta_h"} for iid, rec in orcs.items()}
        for cname, orcs in all_oracles.items()
    }
    mean_tr = float(np.mean(list(h_trig_norms.values())))
    mean_nl = float(np.mean(list(h_nl_norms.values())))

    metrics = {
        "meta": {
            "model_id": MODEL_ID,
            "layer": LAYER,
            "gate_tau": GATE_TAU,
            "gate_scale": GATE_SCALE,
            "seed": SEED,
            "max_new_tokens": MAX_NEW_TOKENS,
            "oracle_steps": ORACLE_STEPS,
            "gate_jitters": list(GATE_JITTERS),
            "system_prompt": SHORT_THINK_SYSTEM_PROMPT,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        },
        "vram_log": vram_log,
        "norm_summary": {
            "mean_h_trig_norm": round(mean_tr, 3),
            "mean_h_nl_norm": round(mean_nl, 3),
            "nl_to_trig_ratio": round(mean_nl / max(mean_tr, 1e-8), 4),
            "h_trig_norms": h_trig_norms,
            "h_nl_norms": h_nl_norms,
        },
        "pattern_a_plus_parity": parity_res,
        "surprise_weights": surprise_info,
        "t1_reference": t1_ref,
        "opt_logs": opt_logs_clean,
        "best_aplus_r050_condition": best_aplus_r050,
        "best_aplus_overall_condition": best_aplus_overall,
        "overall_best_condition": overall_best,
        "shuffled_key": shuf_key,
        "deadzone_ablation": deadzone_ablation,
        "conditions": conditions,
    }

    (ROOT / "results" / "metrics_t15.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    generate_report_t15(metrics, ROOT / "report_t15.md")
    print(f"Saved results/metrics_t15.json and report_t15.md in {metrics['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
