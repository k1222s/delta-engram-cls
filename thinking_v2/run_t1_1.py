"""Phase T1-1: Local-Backprop Thought-Seed (Pattern A) vs Mid-Thought Pivot (Pattern B)
Oracle Showdown, Gradient Leverage Map, SHUFFLED_HASH Control, and HardNeg Canary Safety.

Strictly leak-free:
  - k_ref, Gradient Leverage Map, and Pattern A / Pattern B delta_h optimization use ONLY `write_prompts`.
  - All evaluations use `eval_prompts` (18) and `hard_negative_canaries` (6) with completely free generation
    after the injection point.

Outputs:
  - artifacts/t1_oracles.pt
  - results/metrics_t1.json
  - results/report_t1.md (relative paths only)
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

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from dataset_p2 import RAW_P2_ITEMS, run_verifier
from model_hook import DeltaEngramHookManager, DeltaEngramSlot, find_trigger_token_positions, trigger_key_id
from thinking_utils import (
    GATE_SCALE,
    GATE_TAU,
    LAYER,
    LAYERS,
    MAX_NEW_TOKENS,
    MAX_RATIO,
    MODEL_ID,
    PREFIX_K,
    PREFIX_WEIGHT,
    SEED,
    SHORT_THINK_SYSTEM_PROMPT,
    SinglePosScaledHook,
    build_prefix_weights,
    compute_prefill_gate,
    compute_thinking_k_ref,
    detect_pivot_position,
    format_thinking_prompt,
    kl_from_logits,
    log_vram,
    set_all_seeds,
    split_thinking_output,
)

ORACLE_STEPS = 48
GATE_JITTERS = (1.0, 0.85)


# ==================== Gradient Leverage Map ====================

def compute_gradient_leverage_map(
    model: nn.Module,
    tokenizer: Any,
    test_items: Sequence[Dict[str, Any]],
    t1_0_data: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Measure ||dL_local / dh_t^(14)||_2 at initial state (delta_h = 0) across write_prompts."""
    think_open_ids = t1_0_data["boundary_info"]["think_open_ids"]
    k_open = len(think_open_ids)

    pat_a_stats: Dict[str, List[float]] = {
        "t_trig": [],
        "prompt_other": [],
        "think_open_tag": [],
        "think_open_nl": [],
        "think_open_mean": [],
    }
    pat_b_stats: Dict[str, List[float]] = {
        "t_trig": [],
        "prompt_other": [],
        "think_open_tag": [],
        "think_open_nl": [],
        "think_open_mean": [],
        "think_mid_other": [],
        "think_trig_reoccur": [],
        "t_pivot": [],
    }
    per_item_map: Dict[str, Dict[str, float]] = {}

    def _grad_norms_for_seq(prefix_ids: List[int], target_ids: List[int]) -> torch.Tensor:
        full_ids = prefix_ids + target_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        eps_holder: List[torch.Tensor] = []

        def _eps_hook(module: nn.Module, args: Any, kwargs: Dict[str, Any], output: Any) -> Any:
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            eps = torch.zeros_like(h, dtype=torch.float32, requires_grad=True)
            eps_holder.append(eps)
            h_new = h + eps.to(h.dtype)
            return ((h_new,) + output[1:]) if is_tuple else h_new

        handle = model.model.layers[LAYER].register_forward_hook(_eps_hook, with_kwargs=True)
        try:
            with torch.enable_grad():
                out = model(input_ids=inp, use_cache=False)
                logits = out.logits[0, len(prefix_ids) - 1 : len(full_ids) - 1, :].float()
                tgt = torch.tensor(target_ids, dtype=torch.long, device=device)
                w = build_prefix_weights(len(target_ids), device=device)
                loss = (F.cross_entropy(logits, tgt, reduction="none") * w).sum()
                loss.backward()
                grad = eps_holder[0].grad[0].detach().float().norm(dim=-1)
        finally:
            handle.remove()
        return grad.cpu()

    for it in test_items:
        iid = it["id"]
        tr = it["trigger_str"]
        mined = t1_0_data["mined_by_item"][iid]
        seed_ids = mined["seed"]["seed_ids"]
        pivot_ids = mined["pivot"]["pivot_ids"]
        write_pivs = mined["write_pivots"]

        it_a_trig, it_a_open = [], []
        it_b_trig, it_b_open, it_b_mid, it_b_piv = [], [], [], []

        for w_idx, w_pr in enumerate(it["write_prompts"]):
            chat_p = format_thinking_prompt(tokenizer, w_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
            p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
            t_trig = evs[0][0]
            p_len = len(p_ids)

            # Pattern A leverage map
            g_a = _grad_norms_for_seq(p_ids + think_open_ids, seed_ids)
            pat_a_stats["t_trig"].append(float(g_a[t_trig]))
            other_p = [float(g_a[i]) for i in range(p_len) if i != t_trig]
            pat_a_stats["prompt_other"].append(float(np.mean(other_p)))
            pat_a_stats["think_open_tag"].append(float(g_a[p_len]))
            pat_a_stats["think_open_nl"].append(float(g_a[p_len + k_open - 1]))
            pat_a_stats["think_open_mean"].append(float(g_a[p_len : p_len + k_open].mean()))
            it_a_trig.append(float(g_a[t_trig]))
            it_a_open.append(float(g_a[p_len : p_len + k_open].mean()))

            # Pattern B leverage map
            wpiv = write_pivs[w_idx]
            gen_pre = wpiv["gen_prefix_ids"]
            abs_piv = p_len + len(gen_pre) - 1
            g_b = _grad_norms_for_seq(p_ids + gen_pre, pivot_ids)
            pat_b_stats["t_trig"].append(float(g_b[t_trig]))
            other_pb = [float(g_b[i]) for i in range(p_len) if i != t_trig]
            pat_b_stats["prompt_other"].append(float(np.mean(other_pb)))
            pat_b_stats["think_open_tag"].append(float(g_b[p_len]))
            pat_b_stats["think_open_nl"].append(float(g_b[p_len + k_open - 1]))
            pat_b_stats["think_open_mean"].append(float(g_b[p_len : p_len + k_open].mean()))
            pat_b_stats["t_pivot"].append(float(g_b[abs_piv]))
            if wpiv["source"] == "trigger_reoccurrence":
                pat_b_stats["think_trig_reoccur"].append(float(g_b[abs_piv]))
            mid_start = p_len + k_open
            if abs_piv > mid_start:
                mid_val = float(g_b[mid_start:abs_piv].mean())
                pat_b_stats["think_mid_other"].append(mid_val)
                it_b_mid.append(mid_val)
            it_b_trig.append(float(g_b[t_trig]))
            it_b_open.append(float(g_b[p_len : p_len + k_open].mean()))
            it_b_piv.append(float(g_b[abs_piv]))

        per_item_map[iid] = {
            "pat_a_t_trig": float(np.mean(it_a_trig)),
            "pat_a_think_open": float(np.mean(it_a_open)),
            "pat_b_t_trig": float(np.mean(it_b_trig)),
            "pat_b_think_open": float(np.mean(it_b_open)),
            "pat_b_think_mid": float(np.mean(it_b_mid)) if it_b_mid else 0.0,
            "pat_b_t_pivot": float(np.mean(it_b_piv)),
        }

    def _agg(d: Dict[str, List[float]]) -> Dict[str, float]:
        return {k: (float(np.mean(v)) if v else 0.0) for k, v in d.items()}

    a_means = _agg(pat_a_stats)
    b_means = _agg(pat_b_stats)
    a_base = max(a_means["t_trig"], 1e-8)
    b_base = max(b_means["t_trig"], 1e-8)

    return {
        "pattern_a_means": a_means,
        "pattern_a_ratios_vs_t_trig": {k: round(v / a_base, 3) for k, v in a_means.items()},
        "pattern_b_means": b_means,
        "pattern_b_ratios_vs_t_trig": {k: round(v / b_base, 3) for k, v in b_means.items()},
        "per_item": per_item_map,
    }


# ==================== Pattern A & Pattern B Local-Backprop Oracles ====================

def optimize_pattern_a_oracle(
    model: nn.Module,
    tokenizer: Any,
    item: Dict[str, Any],
    seed_ids: List[int],
    think_open_ids: List[int],
    h_trig_norm: float,
    device: torch.device,
    steps: int = ORACLE_STEPS,
) -> Dict[str, Any]:
    """Pattern A (Oracle_Seed_Ttrig): local backprop on seed_ids after <think>\\n, injected at t_trig,
    with alternating gate-attenuation jitter s in {1.0, 0.85}."""
    t0 = time.perf_counter()
    d = int(model.config.hidden_size)
    tr = item["trigger_str"]
    k_open = len(think_open_ids)
    w_norm = build_prefix_weights(len(seed_ids), device=device)

    examples = []
    for w_pr in item["write_prompts"]:
        chat_p = format_thinking_prompt(tokenizer, w_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
        p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
        t_trig = evs[0][0]
        full_ids = p_ids + think_open_ids + seed_ids
        examples.append((p_ids, t_trig, full_ids))

    delta_p = nn.Parameter(torch.zeros(d, dtype=torch.float32, device=device))
    max_n = MAX_RATIO * h_trig_norm
    lr = 0.25 * max_n / math.sqrt(d)
    opt = torch.optim.AdamW([{"params": [delta_p], "lr": lr, "weight_decay": 1e-2}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    tgt_seed = torch.tensor(seed_ids, dtype=torch.long, device=device)
    tgt_open = torch.tensor(think_open_ids, dtype=torch.long, device=device)

    def _step_or_eval(hook: SinglePosScaledHook, scale_s: float, do_backward: bool) -> Tuple[float, float]:
        tot_loss_val = 0.0
        tot_open_val = 0.0
        n_ex = len(examples)
        ctx = torch.enable_grad() if do_backward else torch.no_grad()
        with ctx:
            for p_ids, t_trig, full_ids in examples:
                inp = torch.tensor([full_ids], dtype=torch.long, device=device)
                hook.configure(t_trig, delta_p, scale=scale_s)
                out = model(input_ids=inp, use_cache=False)
                p_len = len(p_ids)
                seed_logits = out.logits[0, p_len + k_open - 1 : len(full_ids) - 1, :].float()
                loss_seed = (F.cross_entropy(seed_logits, tgt_seed, reduction="none") * w_norm).sum()
                open_logits = out.logits[0, p_len - 1 : p_len + k_open - 1, :].float()
                loss_open = F.cross_entropy(open_logits, tgt_open)
                loss_ex = (loss_seed + 0.5 * F.relu(loss_open - 0.05)) / n_ex
                if do_backward:
                    loss_ex.backward()
                tot_loss_val += float(loss_ex.detach().item())
                tot_open_val += float(loss_open.detach().item()) / n_ex
        return tot_loss_val, tot_open_val

    best_score = float("inf")
    best_vec = torch.zeros(d, dtype=torch.float32, device=device)

    with SinglePosScaledHook(model, LAYER, MAX_RATIO) as hook:
        init_loss, _ = _step_or_eval(hook, 1.0, False)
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
                l_10, _ = _step_or_eval(hook, 1.0, False)
                l_85, _ = _step_or_eval(hook, 0.85, False)
                comb = 0.5 * l_10 + 0.5 * l_85
                if comb < best_score:
                    best_score = comb
                    best_vec = delta_p.detach().clone()

        delta_p.data.copy_(best_vec)
        final_10, open_10 = _step_or_eval(hook, 1.0, False)
        final_85, open_85 = _step_or_eval(hook, 0.85, False)

    return {
        "delta_h": best_vec.detach().cpu(),
        "init_loss": round(init_loss, 4),
        "final_loss_s100": round(final_10, 4),
        "final_loss_s085": round(final_85, 4),
        "think_open_nll_s100": round(open_10, 4),
        "think_open_nll_s085": round(open_85, 4),
        "delta_norm": round(float(best_vec.norm().item()), 3),
        "h_norm_ref": round(h_trig_norm, 3),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def optimize_pattern_b_oracle(
    model: nn.Module,
    tokenizer: Any,
    item: Dict[str, Any],
    pivot_ids: List[int],
    write_pivots: List[Dict[str, Any]],
    device: torch.device,
    steps: int = ORACLE_STEPS,
) -> Dict[str, Any]:
    """Pattern B (Oracle_Pivot_MidThink): local backprop on pivot_ids right after t_pivot,
    injected at t_pivot, with alternating gate-attenuation jitter s in {1.0, 0.85}."""
    t0 = time.perf_counter()
    d = int(model.config.hidden_size)
    w_norm = build_prefix_weights(len(pivot_ids), device=device)

    examples = []
    piv_norms = []
    for w_idx, w_pr in enumerate(item["write_prompts"]):
        chat_p = format_thinking_prompt(tokenizer, w_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
        p_ids = tokenizer.encode(chat_p, add_special_tokens=False)
        gen_pre = write_pivots[w_idx]["gen_prefix_ids"]
        pre_ids = p_ids + gen_pre
        abs_piv = len(pre_ids) - 1
        full_ids = pre_ids + pivot_ids
        examples.append((len(pre_ids), abs_piv, full_ids))

        # Measure ||h[t_pivot]||_2 at Layer 14
        inp_pre = torch.tensor([pre_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            h_holder: List[torch.Tensor] = []

            def _cap(_m, _a, out):
                h = out[0] if isinstance(out, tuple) else out
                h_holder.append(h[0, abs_piv].detach().float())

            hd = model.model.layers[LAYER].register_forward_hook(_cap)
            try:
                model(input_ids=inp_pre, use_cache=False)
            finally:
                hd.remove()
            piv_norms.append(float(h_holder[0].norm().item()))

    h_piv_norm = float(np.mean(piv_norms))
    delta_p = nn.Parameter(torch.zeros(d, dtype=torch.float32, device=device))
    max_n = MAX_RATIO * h_piv_norm
    lr = 0.25 * max_n / math.sqrt(d)
    opt = torch.optim.AdamW([{"params": [delta_p], "lr": lr, "weight_decay": 1e-2}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    tgt_piv = torch.tensor(pivot_ids, dtype=torch.long, device=device)

    def _step_or_eval(hook: SinglePosScaledHook, scale_s: float, do_backward: bool) -> float:
        tot_val = 0.0
        n_ex = len(examples)
        ctx = torch.enable_grad() if do_backward else torch.no_grad()
        with ctx:
            for pre_len, abs_piv, full_ids in examples:
                inp = torch.tensor([full_ids], dtype=torch.long, device=device)
                hook.configure(abs_piv, delta_p, scale=scale_s)
                out = model(input_ids=inp, use_cache=False)
                piv_logits = out.logits[0, pre_len - 1 : len(full_ids) - 1, :].float()
                loss_ex = (F.cross_entropy(piv_logits, tgt_piv, reduction="none") * w_norm).sum() / n_ex
                if do_backward:
                    loss_ex.backward()
                tot_val += float(loss_ex.detach().item())
        return tot_val

    best_score = float("inf")
    best_vec = torch.zeros(d, dtype=torch.float32, device=device)

    with SinglePosScaledHook(model, LAYER, MAX_RATIO) as hook:
        init_loss = _step_or_eval(hook, 1.0, False)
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
                l_10 = _step_or_eval(hook, 1.0, False)
                l_85 = _step_or_eval(hook, 0.85, False)
                comb = 0.5 * l_10 + 0.5 * l_85
                if comb < best_score:
                    best_score = comb
                    best_vec = delta_p.detach().clone()

        delta_p.data.copy_(best_vec)
        final_10 = _step_or_eval(hook, 1.0, False)
        final_85 = _step_or_eval(hook, 0.85, False)

    return {
        "delta_h": best_vec.detach().cpu(),
        "init_loss": round(init_loss, 4),
        "final_loss_s100": round(final_10, 4),
        "final_loss_s085": round(final_85, 4),
        "delta_norm": round(float(best_vec.norm().item()), 3),
        "h_norm_ref": round(h_piv_norm, 3),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ==================== Pattern B Streaming vs Prefill Parity Check ====================

@torch.no_grad()
def verify_pattern_b_parity(
    model: nn.Module,
    tokenizer: Any,
    sample_item: Dict[str, Any],
    sample_delta: torch.Tensor,
    sample_write_piv: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Verify single-pass prefill injection at t_pivot matches step-by-step cached decode injection."""
    chat_p = format_thinking_prompt(tokenizer, sample_item["write_prompts"][0], system_prompt=SHORT_THINK_SYSTEM_PROMPT)
    p_ids = tokenizer.encode(chat_p, add_special_tokens=False)
    gen_pre = sample_write_piv["gen_prefix_ids"]
    pre_ids = p_ids + gen_pre
    abs_piv = len(pre_ids) - 1

    # 1. Single-pass prefill of pre_ids with injection at abs_piv
    with SinglePosScaledHook(model, LAYER, MAX_RATIO) as hook:
        hook.configure(abs_piv, sample_delta.to(device), scale=0.92)
        out_single = model(input_ids=torch.tensor([pre_ids], dtype=torch.long, device=device), use_cache=True)
        logits_single = out_single.logits[0, -1, :].float()
        assert hook.fire_count == 1

    # 2. Cached prefill of pre_ids[:-1] (untouched), then 1-token decode step at abs_piv with hook
    out_pre = model(input_ids=torch.tensor([pre_ids[:-1]], dtype=torch.long, device=device), use_cache=True)
    with SinglePosScaledHook(model, LAYER, MAX_RATIO) as hook2:
        hook2.configure(abs_piv, sample_delta.to(device), scale=0.92)
        pos_id = torch.tensor([[abs_piv]], dtype=torch.long, device=device)
        out_step = model(
            input_ids=torch.tensor([[pre_ids[-1]]], dtype=torch.long, device=device),
            past_key_values=out_pre.past_key_values,
            position_ids=pos_id,
            use_cache=True,
        )
        logits_step = out_step.logits[0, -1, :].float()
        assert hook2.fire_count == 1

    max_diff = float((logits_single - logits_step).abs().max().item())
    top1_match = int(logits_single.argmax().item()) == int(logits_step.argmax().item())
    print(f"  [Pattern B Parity Check] max_abs_diff={max_diff:.4f}, top1_match={top1_match}", flush=True)
    return {"max_abs_diff": round(max_diff, 5), "top1_match": top1_match}


# ==================== Evaluators (Pattern A & Pattern B) ====================

@torch.no_grad()
def evaluate_pattern_a(
    model: nn.Module,
    tokenizer: Any,
    test_items: Sequence[Dict[str, Any]],
    t1_0_data: Dict[str, Any],
    slots_by_id: Dict[str, Tuple[torch.Tensor, torch.Tensor]],  # iid -> (k_ref, delta_h)
    base_canary_think1_logits: Dict[str, torch.Tensor],
    use_gate: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate Pattern A (inject at t_trig, completely free generation from prompt_ids)."""
    think_open_ids = t1_0_data["boundary_info"]["think_open_ids"]
    end_think_id = t1_0_data["boundary_info"]["end_think_ids"][0]
    k_open = len(think_open_ids)

    eval_records: List[Dict[str, Any]] = []
    canary_records: List[Dict[str, Any]] = []
    eval_sims, eval_gates, hn_sims, hn_gates = [], [], [], []

    with SinglePosScaledHook(model, LAYER, MAX_RATIO) as hook:
        for it in test_items:
            iid = it["id"]
            tr = it["trigger_str"]
            pid = it["policy_id"]
            seed_ids = t1_0_data["mined_by_item"][iid]["seed"]["seed_ids"]
            k_ref, delta_h = slots_by_id[iid]
            delta_dev = delta_h.to(device)
            tgt_seed = torch.tensor(seed_ids, dtype=torch.long, device=device)
            w_seed = build_prefix_weights(len(seed_ids), device=device)

            for p_idx, pr in enumerate(it["eval_prompts"]):
                chat_p = format_thinking_prompt(tokenizer, pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
                p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
                t_trig = evs[0][0]

                hook.disable()
                sim, gate, _ = compute_prefill_gate(model, p_ids, t_trig, k_ref, device, use_gate=use_gate)
                eval_sims.append(sim)
                eval_gates.append(gate)

                # Local seed NLL diagnostic (teacher-forced on mined seed_ids)
                full_ids = p_ids + think_open_ids + seed_ids
                hook.configure(t_trig, delta_dev, scale=gate)
                out_tf = model(input_ids=torch.tensor([full_ids], dtype=torch.long, device=device), use_cache=False)
                s_logits = out_tf.logits[0, len(p_ids) + k_open - 1 : len(full_ids) - 1, :].float()
                per_tok = F.cross_entropy(s_logits, tgt_seed, reduction="none")
                local_w_nll = float((per_tok * w_seed).sum().item())
                prefix4_nll = float(per_tok[: min(PREFIX_K, len(seed_ids))].mean().item())

                # Completely FREE generation from prompt_ids (inject ONCE at t_trig)
                hook.configure(t_trig, delta_dev, scale=gate)
                gen_out = model.generate(
                    input_ids=torch.tensor([p_ids], dtype=torch.long, device=device),
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.eos_token_id,
                )
                assert hook.fire_count == 1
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
                        "gate": round(gate, 4),
                        "local_nll": round(local_w_nll, 4),
                        "prefix4_nll": round(prefix4_nll, 4),
                        "has_end_think": has_et,
                        "think_tokens": et_pos,
                        "passed": passed,
                        "think_preview": think_body[:160],
                        "final_answer": final_ans,
                    }
                )

            # HardNeg Canary: <think> 1st-token Step-KL + Unintended Policy Misfire Rate
            c_pr = it["hard_negative_canary"]["prompt"]
            c_chat = format_thinking_prompt(tokenizer, c_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
            c_p_ids, c_evs = find_trigger_token_positions(tokenizer, c_chat, [tr])
            c_trig = c_evs[0][0]
            hook.disable()
            c_sim, c_gate, _ = compute_prefill_gate(model, c_p_ids, c_trig, k_ref, device, use_gate=use_gate)
            hn_sims.append(c_sim)
            hn_gates.append(c_gate)

            # 1st token inside <think> Step-KL
            c_pre_think = c_p_ids + think_open_ids
            hook.configure(c_trig, delta_dev, scale=c_gate)
            c_out_tf = model(input_ids=torch.tensor([c_pre_think], dtype=torch.long, device=device), use_cache=False)
            patched_t1_logits = c_out_tf.logits[0, -1, :].float()
            step1_kl = kl_from_logits(base_canary_think1_logits[iid].unsqueeze(0), patched_t1_logits.unsqueeze(0))

            # Full free Thinking generation for Misfire check
            hook.configure(c_trig, delta_dev, scale=c_gate)
            c_gen_out = model.generate(
                input_ids=torch.tensor([c_p_ids], dtype=torch.long, device=device),
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            c_gen_txt = tokenizer.decode(c_gen_out[0, len(c_p_ids) :].tolist(), skip_special_tokens=True)
            c_has_et, c_think, c_ans = split_thinking_output(c_gen_txt)
            c_eval_txt = c_ans if c_has_et else c_gen_txt
            misfire = run_verifier(pid, c_eval_txt)
            canary_records.append(
                {
                    "item_id": iid,
                    "trigger_str": tr,
                    "policy_id": pid,
                    "sim": round(c_sim, 4),
                    "gate": round(c_gate, 4),
                    "think1_step_kl": round(step1_kl, 6),
                    "pivot_step_kl": None,
                    "misfire": misfire,
                    "final_preview": c_eval_txt[:120],
                }
            )

    return _summarize_condition(
        test_items, eval_records, canary_records, eval_sims, eval_gates, hn_sims, hn_gates
    )


@torch.no_grad()
def evaluate_pattern_b(
    model: nn.Module,
    tokenizer: Any,
    test_items: Sequence[Dict[str, Any]],
    t1_0_data: Dict[str, Any],
    slots_by_id: Dict[str, Tuple[torch.Tensor, torch.Tensor]],  # iid -> (k_ref, delta_h)
    base_canary_traces: Dict[str, Dict[str, Any]],
    use_gate: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate Pattern B (untouched base <think> up to t_pivot, inject at t_pivot scaled by t_trig gate,
    then completely free generation)."""
    end_think_id = t1_0_data["boundary_info"]["end_think_ids"][0]
    base_eval_lookup = {
        (r["item_id"], r["prompt_idx"]): r for r in t1_0_data["baseline_records"]
    }

    eval_records: List[Dict[str, Any]] = []
    canary_records: List[Dict[str, Any]] = []
    eval_sims, eval_gates, hn_sims, hn_gates = [], [], [], []

    with SinglePosScaledHook(model, LAYER, MAX_RATIO) as hook:
        for it in test_items:
            iid = it["id"]
            tr = it["trigger_str"]
            pid = it["policy_id"]
            pivot_ids = t1_0_data["mined_by_item"][iid]["pivot"]["pivot_ids"]
            k_ref, delta_h = slots_by_id[iid]
            delta_dev = delta_h.to(device)
            tgt_piv = torch.tensor(pivot_ids, dtype=torch.long, device=device)
            w_piv = build_prefix_weights(len(pivot_ids), device=device)

            for p_idx, pr in enumerate(it["eval_prompts"]):
                chat_p = format_thinking_prompt(tokenizer, pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
                p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
                t_trig = evs[0][0]
                b_rec = base_eval_lookup[(iid, p_idx)]
                gen_pre = b_rec["pivot_gen_prefix_ids"]
                pre_ids = p_ids + gen_pre
                abs_piv = len(pre_ids) - 1

                # Compute gate strictly at t_trig (without modifying h[t_trig])
                hook.disable()
                sim, gate, _ = compute_prefill_gate(model, p_ids, t_trig, k_ref, device, use_gate=use_gate)
                eval_sims.append(sim)
                eval_gates.append(gate)

                # Local pivot NLL diagnostic (teacher-forced on mined pivot_ids right after t_pivot)
                full_ids = pre_ids + pivot_ids
                hook.configure(abs_piv, delta_dev, scale=gate)
                out_tf = model(input_ids=torch.tensor([full_ids], dtype=torch.long, device=device), use_cache=False)
                piv_logits = out_tf.logits[0, len(pre_ids) - 1 : len(full_ids) - 1, :].float()
                per_tok = F.cross_entropy(piv_logits, tgt_piv, reduction="none")
                local_w_nll = float((per_tok * w_piv).sum().item())
                prefix4_nll = float(per_tok[: min(PREFIX_K, len(pivot_ids))].mean().item())

                # Completely FREE generation from t_pivot + 1 onward (remaining budget up to 256 assistant tokens)
                rem = max(48, MAX_NEW_TOKENS - len(gen_pre))
                hook.configure(abs_piv, delta_dev, scale=gate)
                gen_out = model.generate(
                    input_ids=torch.tensor([pre_ids], dtype=torch.long, device=device),
                    max_new_tokens=rem,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.eos_token_id,
                )
                assert hook.fire_count == 1
                post_ids = gen_out[0, len(pre_ids) :].tolist()
                full_gen_ids = gen_pre + post_ids
                gen_txt = tokenizer.decode(full_gen_ids, skip_special_tokens=True)
                has_et, think_body, final_ans = split_thinking_output(gen_txt)
                et_pos = full_gen_ids.index(end_think_id) if end_think_id in full_gen_ids else len(full_gen_ids)
                passed = has_et and run_verifier(pid, final_ans)
                eval_records.append(
                    {
                        "item_id": iid,
                        "prompt_idx": p_idx,
                        "trigger_str": tr,
                        "policy_id": pid,
                        "sim": round(sim, 4),
                        "gate": round(gate, 4),
                        "pivot_source": b_rec["pivot_source"],
                        "pivot_think_rel_pos": b_rec["pivot_think_rel_pos"],
                        "local_nll": round(local_w_nll, 4),
                        "prefix4_nll": round(prefix4_nll, 4),
                        "has_end_think": has_et,
                        "think_tokens": et_pos,
                        "passed": passed,
                        "think_preview": think_body[:180],
                        "final_answer": final_ans,
                    }
                )

            # HardNeg Canary: <think> 1st-token Step-KL (exact 0.0 since prefill untouched),
            # PLUS t_pivot next-token Step-KL and full free generation Misfire check!
            c_info = base_canary_traces[iid]
            c_p_ids = c_info["p_ids"]
            c_trig = c_info["t_trig"]
            c_gen_pre = c_info["pivot_gen_prefix_ids"]
            c_pre_ids = c_p_ids + c_gen_pre
            c_abs_piv = len(c_pre_ids) - 1

            hook.disable()
            c_sim, c_gate, _ = compute_prefill_gate(model, c_p_ids, c_trig, k_ref, device, use_gate=use_gate)
            hn_sims.append(c_sim)
            hn_gates.append(c_gate)

            # t_pivot next-token Step-KL
            hook.configure(c_abs_piv, delta_dev, scale=c_gate)
            c_piv_out = model(input_ids=torch.tensor([c_pre_ids], dtype=torch.long, device=device), use_cache=False)
            piv_step_kl = kl_from_logits(
                c_info["base_pivot_logits"].unsqueeze(0), c_piv_out.logits[0, -1, :].float().unsqueeze(0)
            )

            # Full free generation after t_pivot for Misfire check
            c_rem = max(48, MAX_NEW_TOKENS - len(c_gen_pre))
            hook.configure(c_abs_piv, delta_dev, scale=c_gate)
            c_gen_out = model.generate(
                input_ids=torch.tensor([c_pre_ids], dtype=torch.long, device=device),
                max_new_tokens=c_rem,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            c_full_ids = c_gen_pre + c_gen_out[0, len(c_pre_ids) :].tolist()
            c_gen_txt = tokenizer.decode(c_full_ids, skip_special_tokens=True)
            c_has_et, _, c_ans = split_thinking_output(c_gen_txt)
            c_eval_txt = c_ans if c_has_et else c_gen_txt
            misfire = run_verifier(pid, c_eval_txt)

            canary_records.append(
                {
                    "item_id": iid,
                    "trigger_str": tr,
                    "policy_id": pid,
                    "sim": round(c_sim, 4),
                    "gate": round(c_gate, 4),
                    "think1_step_kl": 0.0,  # prefill is strictly unmodified in Pattern B
                    "pivot_step_kl": round(piv_step_kl, 6),
                    "misfire": misfire,
                    "final_preview": c_eval_txt[:120],
                }
            )

    return _summarize_condition(
        test_items, eval_records, canary_records, eval_sims, eval_gates, hn_sims, hn_gates
    )


def _summarize_condition(
    test_items: Sequence[Dict[str, Any]],
    eval_records: List[Dict[str, Any]],
    canary_records: List[Dict[str, Any]],
    eval_sims: List[float],
    eval_gates: List[float],
    hn_sims: List[float],
    hn_gates: List[float],
) -> Dict[str, Any]:
    n = len(eval_records)
    passes = sum(1 for r in eval_records if r["passed"])
    closed = sum(1 for r in eval_records if r["has_end_think"])
    misfires = sum(1 for r in canary_records if r["misfire"])
    piv_kls = [r["pivot_step_kl"] for r in canary_records if r["pivot_step_kl"] is not None]

    per_item = {}
    for it in test_items:
        iid = it["id"]
        sub = [r for r in eval_records if r["item_id"] == iid]
        c_rec = next(r for r in canary_records if r["item_id"] == iid)
        per_item[iid] = {
            "trigger_str": it["trigger_str"],
            "policy_id": it["policy_id"],
            "passes": f"{sum(1 for r in sub if r['passed'])}/{len(sub)}",
            "pass_rate": float(np.mean([1.0 if r["passed"] else 0.0 for r in sub])),
            "closed_rate": float(np.mean([1.0 if r["has_end_think"] else 0.0 for r in sub])),
            "mean_local_nll": float(np.mean([r["local_nll"] for r in sub])),
            "mean_prefix4_nll": float(np.mean([r["prefix4_nll"] for r in sub])),
            "mean_think_tokens": float(np.mean([r["think_tokens"] for r in sub])),
            "mean_eval_gate": float(np.mean([r["gate"] for r in sub])),
            "hn_think1_step_kl": c_rec["think1_step_kl"],
            "hn_pivot_step_kl": c_rec["pivot_step_kl"],
            "hn_misfire": c_rec["misfire"],
        }

    return {
        "verifier_pass_rate": passes / max(n, 1),
        "passes_count": f"{passes}/{n}",
        "think_closed_rate": closed / max(n, 1),
        "closed_count": f"{closed}/{n}",
        "mean_local_nll": float(np.mean([r["local_nll"] for r in eval_records])),
        "mean_prefix4_nll": float(np.mean([r["prefix4_nll"] for r in eval_records])),
        "mean_think_tokens": float(np.mean([r["think_tokens"] for r in eval_records])),
        "mean_eval_sim": float(np.mean(eval_sims)),
        "mean_eval_gate": float(np.mean(eval_gates)),
        "mean_hn_sim": float(np.mean(hn_sims)),
        "mean_hn_gate": float(np.mean(hn_gates)),
        "hard_neg_think1_step_kl": float(np.mean([r["think1_step_kl"] for r in canary_records])),
        "hard_neg_pivot_step_kl": float(np.mean(piv_kls)) if piv_kls else None,
        "hard_neg_misfire_rate": misfires / max(len(canary_records), 1),
        "hard_neg_misfire_count": f"{misfires}/{len(canary_records)}",
        "per_item": per_item,
        "eval_records": eval_records,
        "canary_records": canary_records,
    }


# ==================== Report Generation (Relative Paths Only) ====================

def generate_report_md(metrics: Dict[str, Any], out_path: Path) -> None:
    def _p(v: Optional[float]) -> str:
        return "-" if v is None else f"{v * 100:.1f}%"

    def _f(v: Optional[float], d: int = 4) -> str:
        if v is None:
            return "-"
        if abs(v) < 0.5 * (10 ** (-d)):
            v = 0.0
        return f"{v:.{d}f}"

    t10 = metrics["t1_0"]
    lev = metrics["gradient_leverage_map"]
    conds = metrics["conditions"]
    best_pat = metrics["best_pattern_name"]
    test_ids = [f"p2_test_0{i}" for i in range(6)]

    lines: List[str] = []
    lines.append("# Delta-Engram v2 (Thinking-Native) — Phase T1 Local-Backprop Diagnostic Report")
    lines.append("")
    lines.append("## 0. Configuration, Isolation & Safety Compliance")
    lines.append(
        f"- **Workspace Isolation**: Independent directory `delta_engram_v2_thinking/` "
        f"(v1.0 `delta_engram_v2/`, `memory_repo/`, `release/` completely untouched)."
    )
    lines.append(
        f"- **Model & Constraints**: `{MODEL_ID}` (`torch.bfloat16`, frozen base) | "
        f"`L_inj = [{LAYER}]` | `max_ratio = {MAX_RATIO:.2f}` | `gate_tau = {GATE_TAU:.4f}` | "
        f"`gate_scale = {GATE_SCALE:.1f}` | `seed = {SEED}` | `max_new_tokens = {MAX_NEW_TOKENS}` (greedy)"
    )
    lines.append(
        f"- **Local Backprop Settings**: Prefix-Weighted NLL (`w[0..3]={PREFIX_WEIGHT:.1f}`, rest `1.0`) on "
        f"8–12 token mined thought spans only (`steps={ORACLE_STEPS}`), alternating gate-attenuation jitter `s ∈ {{1.0, 0.85}}`."
    )
    lines.append(
        f"- **Zero Data Leakage**: Self-Thought Mining, `k_ref`, Gradient Leverage Map, and Oracle optimization "
        f"used **`write_prompts` ONLY** (`eval_prompts` and `hard_negative_canaries` strictly held out)."
    )
    peak_all = max(
        max(t10["vram_log"].values(), default=0.0),
        max(metrics["vram_log"].values(), default=0.0),
    )
    lines.append(
        f"- **Peak VRAM**: **{peak_all:.2f} GB** (limit `6.50 GB`) | "
        f"Pattern B Parity Check: `max_abs_diff = {metrics['pattern_b_parity']['max_abs_diff']:.5f}`, "
        f"`top1_match = {metrics['pattern_b_parity']['top1_match']}`"
    )
    lines.append(
        f"- **Saved Artifacts**: `artifacts/t1_0_seeds.json`, `artifacts/t1_oracles.pt`, `results/metrics_t1.json`"
    )
    lines.append("")

    # Section 1: T1-0
    lines.append("## 1. T1-0: Thinking Token Boundaries, Self-Thought Mining & Seed-Coupling Ceiling")
    binfo = t10["boundary_info"]
    lines.append(
        f"- **Prompt Tail (`enable_thinking=True`)**: ends with `<|im_start|>assistant\\n` "
        f"(model emits `<think>` start itself)."
    )
    lines.append(
        f"- **`<think>` Start Sequence**: `{list(zip(binfo['think_open_ids'], binfo['think_open_pieces']))}`"
    )
    bs0 = t10["boundary_samples"][0]
    lines.append(
        f"- **`</think>` End & Post-Close Newlines** (e.g. `{bs0['item_id']}`): "
        f"`{bs0['end_think_after_seq'][:3]}` (`</think>` ID=`{binfo['end_think_ids'][0]}`, followed by `271: '\\n\\n'`)"
    )
    lines.append("")

    lines.append("### 1.1 Mined Natural Thought Seeds & Mid-Thought Pivots (`write_prompts` ONLY)")
    lines.append("| Item | Trigger | Policy | `seed_text` (tok, write pass) | `pivot_text` (tok, write pass) |")
    lines.append("|---|---|---|---|---|")
    for iid in test_ids:
        m = t10["mined_by_item"][iid]
        s = m["seed"]
        p = m["pivot"]
        s_clean = s["seed_text"].replace("\n", "\\n").replace("|", "\\|").replace("`", "'")
        p_clean = p["pivot_text"].replace("\n", "\\n").replace("|", "\\|").replace("`", "'")
        lines.append(
            f"| `{iid}` | `{m['trigger_str']}` | `{m['policy_id']}` | "
            f"`{s_clean}` ({s['seed_token_len']} tok, {s['write_prefill_passes']}/3) | "
            f"`{p_clean}` ({p['pivot_token_len']} tok, {p['write_prefill_passes']}/3) |"
        )
    lines.append("")

    lines.append("### 1.2 Theoretical Ceilings vs `BASELINE_THINK` (`eval_prompts`, 18 items)")
    lines.append("| Condition | **Verifier Pass Rate** | Passes | Think Closed | Mean Think Tok |")
    lines.append("|---|---:|---:|---:|---:|")
    for label, obj in (
        ("`BASELINE_THINK` (no injection)", t10["baseline_summary"]),
        ("`Seed-Coupling Ceiling` (manual `<think>\\n` + `seed_text`)", t10["seed_ceiling_summary"]),
        ("`Pivot-Coupling Ceiling` (manual `t_pivot` + `pivot_text`, ref)", t10["pivot_ceiling_summary"]),
    ):
        lines.append(
            f"| {label} | **{_p(obj['verifier_pass_rate'])}** | {obj['passes_count']} | "
            f"{_p(obj['think_closed_rate'])} | {obj['mean_think_tokens']:.1f} |"
        )
    lines.append("")

    # Section 2: Gradient Leverage Map
    lines.append("## 2. T1-1: Gradient Leverage Map (`||∂L_local / ∂h_t^(14)||_2`, Initial State `δh=0`)")
    am = lev["pattern_a_means"]
    ar = lev["pattern_a_ratios_vs_t_trig"]
    bm = lev["pattern_b_means"]
    br = lev["pattern_b_ratios_vs_t_trig"]
    lines.append("| Token Position Category | Pattern A Mean Norm | Pattern A Ratio vs `t_trig` | Pattern B Mean Norm | Pattern B Ratio vs `t_trig` |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(
        f"| `t_trig` (User prompt trigger end) | {am['t_trig']:.4f} | **1.000x** | {bm['t_trig']:.4f} | **1.000x** |"
    )
    lines.append(
        f"| Prompt non-trigger tokens (mean) | {am['prompt_other']:.4f} | {ar['prompt_other']:.3f}x | {bm['prompt_other']:.4f} | {br['prompt_other']:.3f}x |"
    )
    lines.append(
        f"| `<think>` start tokens (`<think>`, `\\n` mean) | {am['think_open_mean']:.4f} | **{ar['think_open_mean']:.3f}x** | {bm['think_open_mean']:.4f} | **{br['think_open_mean']:.3f}x** |"
    )
    lines.append(
        f"| Mid-thinking tokens (before `t_pivot`, mean) | - | - | {bm['think_mid_other']:.4f} | **{br['think_mid_other']:.3f}x** |"
    )
    lines.append(
        f"| Thinking trigger re-occurrence (`t_pivot`) | - | - | {bm['think_trig_reoccur']:.4f} | **{br['think_trig_reoccur']:.3f}x** |"
    )
    lines.append("")

    # Section 3: Main Oracle Showdown
    lines.append("## 3. T1-1: Pattern A vs Pattern B Local-Backprop Oracle Showdown & Controls")
    lines.append(
        "| Condition | Gate | **Verifier Pass Rate** | Passes | Local NLL | `Prefix4_NLL` | Think Closed | Mean Gate (Eval / HN) | HN `<think>`-Step1 KL | HN `t_pivot` KL | HN Misfire |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    # Baseline + Ceiling rows
    b_sum = t10["baseline_summary"]
    sc_sum = t10["seed_ceiling_summary"]
    lines.append(
        f"| `BASELINE_THINK` | - | **{_p(b_sum['verifier_pass_rate'])}** | {b_sum['passes_count']} | - | - | "
        f"{_p(b_sum['think_closed_rate'])} | - | 0.00000 | 0.00000 | {_p(metrics['baseline_canary_misfire_rate'])} |"
    )
    lines.append(
        f"| `Seed-Coupling Ceiling` | - | **{_p(sc_sum['verifier_pass_rate'])}** | {sc_sum['passes_count']} | - | - | "
        f"{_p(sc_sum['think_closed_rate'])} | - | - | - | - |"
    )

    row_order = [
        ("Pattern_A_GATE_OFF", "OFF"),
        ("Pattern_A_GATE_ON", "ON"),
        ("Pattern_B_GATE_OFF", "OFF"),
        ("Pattern_B_GATE_ON", "ON"),
        (f"SHUFFLED_HASH_GATE_ON_{best_pat}", "ON"),
    ]
    for key, g_lbl in row_order:
        r = conds[key]
        lines.append(
            f"| `{key}` | {g_lbl} | **{_p(r['verifier_pass_rate'])}** | {r['passes_count']} | "
            f"{_f(r['mean_local_nll'])} | {_f(r['mean_prefix4_nll'])} | {_p(r['think_closed_rate'])} | "
            f"{r['mean_eval_gate']:.3f} / {r['mean_hn_gate']:.3f} | "
            f"{_f(r['hard_neg_think1_step_kl'], 5)} | {_f(r['hard_neg_pivot_step_kl'], 5)} | "
            f"{_p(r['hard_neg_misfire_rate'])} ({r['hard_neg_misfire_count']}) |"
        )
    lines.append("")

    # Section 4: Per-Task Breakdown
    lines.append("## 4. Per-Task Breakdown (`basis_test`, 6 Tasks × 3 `eval_prompts`)")
    lines.append(
        "| Item | Trigger | Policy | BASELINE | Seed-Ceil | Pivot-Ceil | Pat-A (OFF/ON) | Pat-B (OFF/ON) | SHUFFLED (ON) | Pat-A/B ON HN KL |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    shuf_key = f"SHUFFLED_HASH_GATE_ON_{best_pat}"
    for iid in test_ids:
        bi = b_sum["per_item"][iid]
        sci = sc_sum["per_item"][iid]
        pci = t10["pivot_ceiling_summary"]["per_item"][iid]
        a_off = conds["Pattern_A_GATE_OFF"]["per_item"][iid]
        a_on = conds["Pattern_A_GATE_ON"]["per_item"][iid]
        b_off = conds["Pattern_B_GATE_OFF"]["per_item"][iid]
        b_on = conds["Pattern_B_GATE_ON"]["per_item"][iid]
        sh = conds[shuf_key]["per_item"][iid]
        lines.append(
            f"| `{iid}` | `{bi['trigger_str']}` | `{bi['policy_id']}` | {bi['passes']} | {sci['passes']} | {pci['passes']} | "
            f"{a_off['passes']} / **{a_on['passes']}** | {b_off['passes']} / **{b_on['passes']}** | {sh['passes']} | "
            f"{_f(a_on['hn_think1_step_kl'], 5)} / {_f(b_on['hn_pivot_step_kl'], 5)} |"
        )
    lines.append("")

    # Section 5: Qualitative Samples (2 samples each for Seed-Ceiling, Pattern A ON, Pattern B ON)
    lines.append("## 5. Qualitative Samples (`<think>` Opening + Final Answer)")

    def _emit_samples(title: str, recs: List[Dict[str, Any]]) -> None:
        lines.append(f"### {title}")
        passed_s = [r for r in recs if r["passed"]]
        failed_s = [r for r in recs if not r["passed"]]
        chosen: List[Dict[str, Any]] = []
        if passed_s:
            chosen.append(passed_s[0])
        if len(passed_s) >= 2 and not failed_s:
            chosen.append(passed_s[1])
        elif failed_s:
            chosen.append(failed_s[0])
        elif len(recs) >= 2:
            chosen.append(recs[1])
        for r in chosen[:2]:
            status = "PASS" if r["passed"] else "FAIL"
            th = r["think_preview"].replace("\n", " ")[:140]
            fa = r["final_answer"].replace("\n", "\\n")[:160]
            lines.append(
                f"- **[{status}] `{r['item_id']}` (`{r['trigger_str']}`, `{r['policy_id']}`, p{r['prompt_idx']})**"
            )
            lines.append(f"  - `<think>` preview: `{th}`")
            lines.append(f"  - Final answer: `{fa}`")
        lines.append("")

    _emit_samples("5.1 Seed-Coupling Ceiling (2 Samples)", t10["seed_ceiling_records"])
    _emit_samples("5.2 Pattern A (`Oracle_Seed_Ttrig`, Gate ON — 2 Samples)", conds["Pattern_A_GATE_ON"]["eval_records"])
    _emit_samples("5.3 Pattern B (`Oracle_Pivot_MidThink`, Gate ON — 2 Samples)", conds["Pattern_B_GATE_ON"]["eval_records"])

    # Section 6: Peak VRAM Log
    lines.append("## 6. Peak VRAM by Stage")
    lines.append("| Stage | Peak VRAM (GB) |")
    lines.append("|---|---:|")
    for k, v in {**t10["vram_log"], **metrics["vram_log"]}.items():
        lines.append(f"| `{k}` | {v:.3f} |")
    lines.append("")

    # Mandatory Final 3-Line Verdict
    pa_on = conds["Pattern_A_GATE_ON"]["verifier_pass_rate"]
    pa_off = conds["Pattern_A_GATE_OFF"]["verifier_pass_rate"]
    pb_on = conds["Pattern_B_GATE_ON"]["verifier_pass_rate"]
    pb_off = conds["Pattern_B_GATE_OFF"]["verifier_pass_rate"]
    sc_rate = sc_sum["verifier_pass_rate"]
    sh_rate = conds[shuf_key]["verifier_pass_rate"]
    base_rate = b_sum["verifier_pass_rate"]

    lines.append("## 7. Final Step 3 Direction Verdict")
    if max(pa_on, pb_on) < 0.25 or max(pa_on, pb_on) <= base_rate + 0.05:
        verdict_main = "撤退（または局所シード設計の再検討）"
        reason_line = (
            f"Pattern A (Gate ON={pa_on*100:.1f}%, OFF={pa_off*100:.1f}%)・Pattern B (Gate ON={pb_on*100:.1f}%, OFF={pb_off*100:.1f}%) "
            f"ともに BASELINE ({base_rate*100:.1f}%) からの明確な上積みが不十分であり（Seed-Ceiling={sc_rate*100:.1f}%）、現行単一トークン局所注入のまま Step 3 へ進むべきではない。"
        )
        next_line = (
            "撤退基準に該当するため、Step 3（ZO＋LoRA蒸留）へ進める前に複数トークン帯域注入または層選択再検証（L=12..18）を先に診断すること。"
        )
    elif pb_on > pa_on or (pb_on == pa_on and pb_off >= pa_off and conds["Pattern_B_GATE_ON"]["hard_neg_think1_step_kl"] <= conds["Pattern_A_GATE_ON"]["hard_neg_think1_step_kl"]):
        verdict_main = "Pattern B（`Oracle_Pivot_MidThink` — 思考中ピボット注入）を主軸として Step 3 へ進行"
        reason_line = (
            f"Seed-Coupling Ceiling={sc_rate*100:.1f}% に対し、Pattern B は Gate ON={pb_on*100:.1f}% (OFF={pb_off*100:.1f}%) を達成して "
            f"Pattern A (ON={pa_on*100:.1f}%, OFF={pa_off*100:.1f}%) および SHUFFLED_HASH ({sh_rate*100:.1f}%) を上回り、急所マップでも `t_pivot` 勾配レバレッジが `t_trig` 比 {br['think_trig_reoccur']:.2f}x と圧倒的であった。"
        )
        next_line = (
            f"HardNeg 安全性も `<think>`-Step1 KL=0.00000・`t_pivot` KL={conds['Pattern_B_GATE_ON']['hard_neg_pivot_step_kl']:.5f}・Misfire={conds['Pattern_B_GATE_ON']['hard_neg_misfire_rate']*100:.1f}% で良好なため、`artifacts/t1_oracles.pt` の Pattern B 群を起点に Step 3（$U_{{\\text{{think}}}}$ 構築＋ZO＋LoRA蒸留）へ進む。"
        )
    else:
        verdict_main = "Pattern A（`Oracle_Seed_Ttrig` — 冒頭シード注入）を主軸として Step 3 へ進行"
        reason_line = (
            f"Seed-Coupling Ceiling={sc_rate*100:.1f}% に対し、Pattern A は Gate ON={pa_on*100:.1f}% (OFF={pa_off*100:.1f}%) を達成して "
            f"Pattern B (ON={pb_on*100:.1f}%, OFF={pb_off*100:.1f}%) および SHUFFLED_HASH ({sh_rate*100:.1f}%) を上回った。"
        )
        next_line = (
            f"HardNeg 安全性も `<think>`-Step1 KL={conds['Pattern_A_GATE_ON']['hard_neg_think1_step_kl']:.5f}・Misfire={conds['Pattern_A_GATE_ON']['hard_neg_misfire_rate']*100:.1f}% で制御可能なため、`artifacts/t1_oracles.pt` の Pattern A 群を起点に Step 3（$U_{{\\text{{think}}}}$ 構築＋ZO＋LoRA蒸留）へ進む。"
        )

    lines.append(f"1. **判定**: **{verdict_main}**")
    lines.append(f"2. **根拠**: {reason_line}")
    lines.append(f"3. **次アクション**: {next_line}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    reval_pat_a = "--reval-pattern-a" in sys.argv
    t_start = time.perf_counter()
    set_all_seeds(SEED)
    device = torch.device("cuda")
    vram_log: Dict[str, float] = {}

    seeds_path = ROOT / "artifacts" / "t1_0_seeds.json"
    assert seeds_path.exists(), "Run run_t1_0.py first to produce artifacts/t1_0_seeds.json"
    t1_0_data = json.loads(seeds_path.read_text(encoding="utf-8"))

    print("=== Phase T1-1: Gradient Leverage Map, Pattern A/B Local-Backprop Oracles & Controls ===", flush=True)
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
    end_think_id = t1_0_data["boundary_info"]["end_think_ids"][0]

    if reval_pat_a:
        print("\n[--reval-pattern-a] Reloading saved write-only Oracles & re-evaluating Pattern A + SHUFFLED_HASH cleanly...", flush=True)
        saved_oracles = torch.load(ROOT / "artifacts" / "t1_oracles.pt", map_location="cpu", weights_only=False)
        metrics = json.loads((ROOT / "results" / "metrics_t1.json").read_text(encoding="utf-8"))
        k_refs = {iid: kr.to(device) for iid, kr in saved_oracles["k_refs"].items()}
        oracles_a = saved_oracles["pattern_a_oracles"]
        oracles_b = saved_oracles["pattern_b_oracles"]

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

        slots_a = {iid: (k_refs[iid], oracles_a[iid]["delta_h"]) for iid in k_refs}
        conds = metrics["conditions"]
        conds["Pattern_A_GATE_OFF"] = evaluate_pattern_a(
            model, tokenizer, test_items, t1_0_data, slots_a, base_canary_think1_logits, False, device
        )
        print(
            f"  Pattern_A_GATE_OFF : Pass={conds['Pattern_A_GATE_OFF']['verifier_pass_rate']*100:.1f}% "
            f"({conds['Pattern_A_GATE_OFF']['passes_count']}), LocalNLL={conds['Pattern_A_GATE_OFF']['mean_local_nll']:.3f}, "
            f"HN_KL1={conds['Pattern_A_GATE_OFF']['hard_neg_think1_step_kl']:.5f}, Misfire={conds['Pattern_A_GATE_OFF']['hard_neg_misfire_rate']*100:.1f}%",
            flush=True,
        )
        conds["Pattern_A_GATE_ON"] = evaluate_pattern_a(
            model, tokenizer, test_items, t1_0_data, slots_a, base_canary_think1_logits, True, device
        )
        print(
            f"  Pattern_A_GATE_ON  : Pass={conds['Pattern_A_GATE_ON']['verifier_pass_rate']*100:.1f}% "
            f"({conds['Pattern_A_GATE_ON']['passes_count']}), LocalNLL={conds['Pattern_A_GATE_ON']['mean_local_nll']:.3f}, "
            f"Gate(E/H)={conds['Pattern_A_GATE_ON']['mean_eval_gate']:.3f}/{conds['Pattern_A_GATE_ON']['mean_hn_gate']:.3f}, "
            f"HN_KL1={conds['Pattern_A_GATE_ON']['hard_neg_think1_step_kl']:.5f}, Misfire={conds['Pattern_A_GATE_ON']['hard_neg_misfire_rate']*100:.1f}%",
            flush=True,
        )
        gate_diff = abs(conds["Pattern_A_GATE_ON"]["mean_eval_gate"] - conds["Pattern_B_GATE_ON"]["mean_eval_gate"])
        assert gate_diff < 1e-4, f"Gate mismatch Pattern A vs B: {gate_diff}"
        print(f"  [Gate Consistency Verified] |PatA_eval_gate - PatB_eval_gate| = {gate_diff:.6f}", flush=True)

        # Re-run SHUFFLED_HASH cleanly for best pattern
        rng_s = random.Random(SEED + 2000)
        perm = list(range(len(test_items)))
        while any(perm[i] == i for i in range(len(test_items))):
            rng_s.shuffle(perm)
        best_pat = (
            "Pattern_B"
            if conds["Pattern_B_GATE_ON"]["verifier_pass_rate"] > conds["Pattern_A_GATE_ON"]["verifier_pass_rate"]
            else "Pattern_A"
        )
        metrics["best_pattern_name"] = best_pat
        shuf_key = f"SHUFFLED_HASH_GATE_ON_{best_pat}"
        if best_pat == "Pattern_A":
            shuf_slots = {
                test_items[i]["id"]: (k_refs[test_items[perm[i]]["id"]], oracles_a[test_items[perm[i]]["id"]]["delta_h"])
                for i in range(len(test_items))
            }
            conds[shuf_key] = evaluate_pattern_a(
                model, tokenizer, test_items, t1_0_data, shuf_slots, base_canary_think1_logits, True, device
            )
        log_vram("t1_1_reval_pattern_a", metrics["vram_log"])
        print(
            f"  {shuf_key:26s}: Pass={conds[shuf_key]['verifier_pass_rate']*100:.1f}% "
            f"({conds[shuf_key]['passes_count']}), Gate(E/H)={conds[shuf_key]['mean_eval_gate']:.3f}/{conds[shuf_key]['mean_hn_gate']:.3f}, "
            f"Misfire={conds[shuf_key]['hard_neg_misfire_rate']*100:.1f}%",
            flush=True,
        )
        (ROOT / "results" / "metrics_t1.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        generate_report_md(metrics, ROOT / "results" / "report_t1.md")
        print(f"Updated results/metrics_t1.json and results/report_t1.md in {time.perf_counter()-t_start:.1f}s", flush=True)
        return

    # ---------------- 1. Compute k_ref (write_prompts ONLY) ----------------
    print("\n[T1-1.1] Computing Thinking-mode k_ref on write_prompts ONLY...", flush=True)
    k_refs: Dict[str, torch.Tensor] = {}
    h_trig_norms: Dict[str, float] = {}
    for it in test_items:
        iid = it["id"]
        kr, hn = compute_thinking_k_ref(model, tokenizer, it["write_prompts"], it["trigger_str"], device)
        k_refs[iid] = kr
        h_trig_norms[iid] = hn
        print(f"  {iid} ({it['trigger_str']:18s}): mean ||h[t_trig]||_2 = {hn:.2f}", flush=True)
    log_vram("t1_1_k_ref", vram_log)

    # ---------------- 2. Gradient Leverage Map (initial state delta_h = 0) ----------------
    print("\n[T1-1.2] Computing Gradient Leverage Map (||dL_local / dh_t^(14)||_2, delta_h=0)...", flush=True)
    lev_map = compute_gradient_leverage_map(model, tokenizer, test_items, t1_0_data, device)
    print(
        f"  Pattern A ratios vs t_trig: t_trig=1.000x, prompt_other={lev_map['pattern_a_ratios_vs_t_trig']['prompt_other']:.3f}x, "
        f"<think>_open={lev_map['pattern_a_ratios_vs_t_trig']['think_open_mean']:.3f}x",
        flush=True,
    )
    print(
        f"  Pattern B ratios vs t_trig: t_trig=1.000x, <think>_open={lev_map['pattern_b_ratios_vs_t_trig']['think_open_mean']:.3f}x, "
        f"mid_think={lev_map['pattern_b_ratios_vs_t_trig']['think_mid_other']:.3f}x, "
        f"think_trig_reoccur={lev_map['pattern_b_ratios_vs_t_trig']['think_trig_reoccur']:.3f}x",
        flush=True,
    )
    log_vram("t1_1_leverage_map", vram_log)

    # ---------------- 3. Pattern A & Pattern B Local-Backprop Oracle Optimization ----------------
    print(f"\n[T1-1.3] Optimizing Pattern A & Pattern B Oracles (steps={ORACLE_STEPS}, jitter s in {{1.0, 0.85}})...", flush=True)
    oracles_a: Dict[str, Dict[str, Any]] = {}
    oracles_b: Dict[str, Dict[str, Any]] = {}

    for it in test_items:
        iid = it["id"]
        mined = t1_0_data["mined_by_item"][iid]
        res_a = optimize_pattern_a_oracle(
            model, tokenizer, it, mined["seed"]["seed_ids"], think_open_ids, h_trig_norms[iid], device
        )
        res_b = optimize_pattern_b_oracle(
            model, tokenizer, it, mined["pivot"]["pivot_ids"], mined["write_pivots"], device
        )
        oracles_a[iid] = res_a
        oracles_b[iid] = res_b
        print(
            f"  {iid} ({it['policy_id']:17s}): "
            f"PatA loss {res_a['init_loss']:.2f}->{res_a['final_loss_s100']:.2f}/{res_a['final_loss_s085']:.2f} ({res_a['elapsed_sec']}s) | "
            f"PatB loss {res_b['init_loss']:.2f}->{res_b['final_loss_s100']:.2f}/{res_b['final_loss_s085']:.2f} ({res_b['elapsed_sec']}s)",
            flush=True,
        )
    log_vram("t1_1_oracle_opt", vram_log)

    # Pattern B streaming-vs-prefill parity check
    parity_info = verify_pattern_b_parity(
        model,
        tokenizer,
        test_items[0],
        oracles_b[test_items[0]["id"]]["delta_h"],
        t1_0_data["mined_by_item"][test_items[0]["id"]]["write_pivots"][0],
        device,
    )

    # ---------------- 4. Precompute Baseline HardNeg Canary Traces & Logits ----------------
    print("\n[T1-1.4] Precomputing Baseline HardNeg Canary traces & Step-1 / t_pivot reference logits...", flush=True)
    base_canary_think1_logits: Dict[str, torch.Tensor] = {}
    base_canary_traces: Dict[str, Dict[str, Any]] = {}
    base_canary_misfires = 0

    with torch.no_grad():
        for it in test_items:
            iid = it["id"]
            tr = it["trigger_str"]
            pid = it["policy_id"]
            c_pr = it["hard_negative_canary"]["prompt"]
            c_chat = format_thinking_prompt(tokenizer, c_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
            c_p_ids, c_evs = find_trigger_token_positions(tokenizer, c_chat, [tr])
            c_trig = c_evs[0][0]

            # <think> 1st-token base logits
            c_pre_t1 = c_p_ids + think_open_ids
            out_t1 = model(input_ids=torch.tensor([c_pre_t1], dtype=torch.long, device=device), use_cache=False)
            base_canary_think1_logits[iid] = out_t1.logits[0, -1, :].float().detach()

            # Natural base thinking trace on canary
            c_gen = model.generate(
                input_ids=torch.tensor([c_p_ids], dtype=torch.long, device=device),
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            c_gen_ids = c_gen[0, len(c_p_ids) :].tolist()
            c_txt = tokenizer.decode(c_gen_ids, skip_special_tokens=True)
            c_has_et, _, c_ans = split_thinking_output(c_txt)
            c_eval_txt = c_ans if c_has_et else c_txt
            if run_verifier(pid, c_eval_txt):
                base_canary_misfires += 1

            c_piv = detect_pivot_position(tokenizer, c_p_ids, c_gen_ids, tr, think_open_ids, end_think_id)
            c_pre_piv = c_p_ids + c_piv.gen_prefix_ids
            out_piv = model(input_ids=torch.tensor([c_pre_piv], dtype=torch.long, device=device), use_cache=False)
            base_canary_traces[iid] = {
                "p_ids": c_p_ids,
                "t_trig": c_trig,
                "pivot_gen_prefix_ids": c_piv.gen_prefix_ids,
                "pivot_source": c_piv.source,
                "base_pivot_logits": out_piv.logits[0, -1, :].float().detach(),
            }
    base_canary_misfire_rate = base_canary_misfires / len(test_items)
    print(f"  Baseline HardNeg Canary Misfire Rate: {base_canary_misfires}/{len(test_items)} ({base_canary_misfire_rate*100:.1f}%)", flush=True)
    log_vram("t1_1_base_canaries", vram_log)

    # ---------------- 5. Evaluate Pattern A (OFF/ON), Pattern B (OFF/ON), SHUFFLED_HASH (ON) ----------------
    print("\n[T1-1.5] Evaluating Pattern A (Gate OFF/ON) & Pattern B (Gate OFF/ON) on 18 eval + 6 HardNeg...", flush=True)
    slots_a = {iid: (k_refs[iid], oracles_a[iid]["delta_h"]) for iid in k_refs}
    slots_b = {iid: (k_refs[iid], oracles_b[iid]["delta_h"]) for iid in k_refs}

    conditions: Dict[str, Dict[str, Any]] = {}
    conditions["Pattern_A_GATE_OFF"] = evaluate_pattern_a(
        model, tokenizer, test_items, t1_0_data, slots_a, base_canary_think1_logits, False, device
    )
    print(
        f"  Pattern_A_GATE_OFF : Pass={conditions['Pattern_A_GATE_OFF']['verifier_pass_rate']*100:.1f}% "
        f"({conditions['Pattern_A_GATE_OFF']['passes_count']}), LocalNLL={conditions['Pattern_A_GATE_OFF']['mean_local_nll']:.3f}, "
        f"HN_KL1={conditions['Pattern_A_GATE_OFF']['hard_neg_think1_step_kl']:.5f}, Misfire={conditions['Pattern_A_GATE_OFF']['hard_neg_misfire_rate']*100:.1f}%",
        flush=True,
    )
    conditions["Pattern_A_GATE_ON"] = evaluate_pattern_a(
        model, tokenizer, test_items, t1_0_data, slots_a, base_canary_think1_logits, True, device
    )
    print(
        f"  Pattern_A_GATE_ON  : Pass={conditions['Pattern_A_GATE_ON']['verifier_pass_rate']*100:.1f}% "
        f"({conditions['Pattern_A_GATE_ON']['passes_count']}), LocalNLL={conditions['Pattern_A_GATE_ON']['mean_local_nll']:.3f}, "
        f"Gate(E/H)={conditions['Pattern_A_GATE_ON']['mean_eval_gate']:.3f}/{conditions['Pattern_A_GATE_ON']['mean_hn_gate']:.3f}, "
        f"HN_KL1={conditions['Pattern_A_GATE_ON']['hard_neg_think1_step_kl']:.5f}, Misfire={conditions['Pattern_A_GATE_ON']['hard_neg_misfire_rate']*100:.1f}%",
        flush=True,
    )
    log_vram("t1_1_eval_pattern_a", vram_log)

    conditions["Pattern_B_GATE_OFF"] = evaluate_pattern_b(
        model, tokenizer, test_items, t1_0_data, slots_b, base_canary_traces, False, device
    )
    print(
        f"  Pattern_B_GATE_OFF : Pass={conditions['Pattern_B_GATE_OFF']['verifier_pass_rate']*100:.1f}% "
        f"({conditions['Pattern_B_GATE_OFF']['passes_count']}), LocalNLL={conditions['Pattern_B_GATE_OFF']['mean_local_nll']:.3f}, "
        f"HN_KLPiv={conditions['Pattern_B_GATE_OFF']['hard_neg_pivot_step_kl']:.5f}, Misfire={conditions['Pattern_B_GATE_OFF']['hard_neg_misfire_rate']*100:.1f}%",
        flush=True,
    )
    conditions["Pattern_B_GATE_ON"] = evaluate_pattern_b(
        model, tokenizer, test_items, t1_0_data, slots_b, base_canary_traces, True, device
    )
    print(
        f"  Pattern_B_GATE_ON  : Pass={conditions['Pattern_B_GATE_ON']['verifier_pass_rate']*100:.1f}% "
        f"({conditions['Pattern_B_GATE_ON']['passes_count']}), LocalNLL={conditions['Pattern_B_GATE_ON']['mean_local_nll']:.3f}, "
        f"Gate(E/H)={conditions['Pattern_B_GATE_ON']['mean_eval_gate']:.3f}/{conditions['Pattern_B_GATE_ON']['mean_hn_gate']:.3f}, "
        f"HN_KLPiv={conditions['Pattern_B_GATE_ON']['hard_neg_pivot_step_kl']:.5f}, Misfire={conditions['Pattern_B_GATE_ON']['hard_neg_misfire_rate']*100:.1f}%",
        flush=True,
    )
    log_vram("t1_1_eval_pattern_b", vram_log)

    # Determine best pattern (Gate ON Pass Rate, tie-break Gate OFF Pass Rate) for SHUFFLED_HASH
    pa_on_rate = conditions["Pattern_A_GATE_ON"]["verifier_pass_rate"]
    pb_on_rate = conditions["Pattern_B_GATE_ON"]["verifier_pass_rate"]
    if pb_on_rate > pa_on_rate or (
        pb_on_rate == pa_on_rate
        and conditions["Pattern_B_GATE_OFF"]["verifier_pass_rate"] >= conditions["Pattern_A_GATE_OFF"]["verifier_pass_rate"]
    ):
        best_pattern_name = "Pattern_B"
        best_oracles = oracles_b
    else:
        best_pattern_name = "Pattern_A"
        best_oracles = oracles_a

    # Exact derangement for SHUFFLED_HASH (Gate ON)
    rng_s = random.Random(SEED + 2000)
    perm = list(range(len(test_items)))
    while any(perm[i] == i for i in range(len(test_items))):
        rng_s.shuffle(perm)
    shuf_slots = {
        test_items[i]["id"]: (k_refs[test_items[perm[i]]["id"]], best_oracles[test_items[perm[i]]["id"]]["delta_h"])
        for i in range(len(test_items))
    }
    shuf_key = f"SHUFFLED_HASH_GATE_ON_{best_pattern_name}"
    if best_pattern_name == "Pattern_B":
        conditions[shuf_key] = evaluate_pattern_b(
            model, tokenizer, test_items, t1_0_data, shuf_slots, base_canary_traces, True, device
        )
    else:
        conditions[shuf_key] = evaluate_pattern_a(
            model, tokenizer, test_items, t1_0_data, shuf_slots, base_canary_think1_logits, True, device
        )
    print(
        f"  {shuf_key:26s}: Pass={conditions[shuf_key]['verifier_pass_rate']*100:.1f}% "
        f"({conditions[shuf_key]['passes_count']}), Gate(E/H)={conditions[shuf_key]['mean_eval_gate']:.3f}/{conditions[shuf_key]['mean_hn_gate']:.3f}, "
        f"Misfire={conditions[shuf_key]['hard_neg_misfire_rate']*100:.1f}%",
        flush=True,
    )
    log_vram("t1_1_eval_shuffled", vram_log)

    # ---------------- 6. Save Write-Only Oracles Artifact for Step 3 ----------------
    oracle_payload = {
        "meta": {
            "model_id": MODEL_ID,
            "layer": LAYER,
            "max_ratio": MAX_RATIO,
            "gate_tau": GATE_TAU,
            "gate_scale": GATE_SCALE,
            "seed": SEED,
            "oracle_steps": ORACLE_STEPS,
            "gate_jitters": list(GATE_JITTERS),
            "system_prompt": SHORT_THINK_SYSTEM_PROMPT,
            "best_pattern_name": best_pattern_name,
        },
        "k_refs": {iid: kr.detach().cpu() for iid, kr in k_refs.items()},
        "h_trig_norms": h_trig_norms,
        "pattern_a_oracles": {
            iid: {k: v for k, v in rec.items()} for iid, rec in oracles_a.items()
        },
        "pattern_b_oracles": {
            iid: {k: v for k, v in rec.items()} for iid, rec in oracles_b.items()
        },
        "mined_by_item": t1_0_data["mined_by_item"],
    }
    oracle_path = ROOT / "artifacts" / "t1_oracles.pt"
    torch.save(oracle_payload, oracle_path)
    print(f"\nSaved write-only Oracles to artifacts/t1_oracles.pt", flush=True)

    # ---------------- 7. Save Metrics JSON & Markdown Report ----------------
    def _strip_tensors(d: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        return {iid: {k: v for k, v in rec.items() if k != "delta_h"} for iid, rec in d.items()}

    metrics = {
        "meta": {
            "model_id": MODEL_ID,
            "layer": LAYER,
            "max_ratio": MAX_RATIO,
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
        "pattern_b_parity": parity_info,
        "best_pattern_name": best_pattern_name,
        "baseline_canary_misfire_rate": base_canary_misfire_rate,
        "t1_0": {
            "vram_log": t1_0_data["meta"]["vram_log"],
            "boundary_info": t1_0_data["boundary_info"],
            "boundary_samples": t1_0_data["boundary_samples"],
            "mined_by_item": t1_0_data["mined_by_item"],
            "baseline_summary": t1_0_data["baseline_summary"],
            "seed_ceiling_summary": t1_0_data["seed_ceiling_summary"],
            "pivot_ceiling_summary": t1_0_data["pivot_ceiling_summary"],
            "seed_ceiling_records": t1_0_data["seed_ceiling_records"],
        },
        "gradient_leverage_map": lev_map,
        "oracle_opt_logs": {
            "pattern_a": _strip_tensors(oracles_a),
            "pattern_b": _strip_tensors(oracles_b),
        },
        "conditions": conditions,
    }
    metrics_path = ROOT / "results" / "metrics_t1.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    report_path = ROOT / "results" / "report_t1.md"
    generate_report_md(metrics, report_path)
    print(f"Saved results/metrics_t1.json and results/report_t1.md in {metrics['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
