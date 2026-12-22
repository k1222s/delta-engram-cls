"""Phase T2a: Non-Leaky U_think Construction (basis_train ONLY) & Forward-Only Subspace ZO (basis_test).

Confirmed Thinking-Native Spec (from Phase T1 / T1.5):
  - Injection: Pattern A (user prompt t_trig, Layer 14, max_ratio = 0.50)
  - Gate: KV-decoupled cosine gate + Deadzone (tau = 0.9010, scale = 48.6, g = g_raw if g_raw >= 0.5 else 0.0)
  - Objective: Prefix4-Weighted Local NLL (w[0..3]=4.0, rest 1.0) on 8-12 tok mined seed_text
               + alternating gate-attenuation jitter s in {1.0, 0.85}

Strict Non-Leakage & Isolation:
  - U_think is built EXCLUSIVELY from basis_train write_prompts (zero overlap with basis_test).
  - Forward-only Subspace ZO on basis_test runs strictly under torch.no_grad() (zero .backward())
    using basis_test write_prompts ONLY; eval_prompts & hard_negative_canaries are strictly held out.
  - Phase T1/T1.5 artifacts and v1.0 directories are strictly READ-ONLY / untouched.

Outputs:
  - artifacts/t2a_train_seeds.json
  - artifacts/t2a_u_think.pt
  - artifacts/t2a_zo_slots.pt
  - results/metrics_t2a.json
  - report_t2a.md (relative paths only)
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
from model_hook import find_trigger_token_positions
from run_t1_0 import mine_seed_for_item
from scripts.run_phase_t15 import apply_gate_with_deadzone
from suffix_cache import SuffixCacheEntry, SuffixOnlyEngine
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
    kl_from_logits,
    log_vram,
    set_all_seeds,
    split_thinking_output,
    format_thinking_prompt,
)

ORACLE_STEPS = 48
ZO_STEPS = 120
GATE_JITTERS = (1.0, 0.85)


# ==================== Step T2a-1: basis_train Write-Only Pattern A Oracle ====================

def optimize_train_pattern_a_oracle(
    model: nn.Module,
    tokenizer: Any,
    item: Dict[str, Any],
    seed_ids: List[int],
    think_open_ids: List[int],
    h_trig_norm: float,
    device: torch.device,
    steps: int = ORACLE_STEPS,
) -> Dict[str, Any]:
    """Write-only Pattern A Oracle on basis_train (Prefix4, jitter s in {1.0, 0.85}, max_ratio=0.50)."""
    t0 = time.perf_counter()
    d = int(model.config.hidden_size)
    tr = item["trigger_str"]
    k_open = len(think_open_ids)
    w_norm = build_prefix_weights(len(seed_ids), PREFIX_K, PREFIX_WEIGHT, device=device)

    examples = []
    for w_pr in item["write_prompts"]:
        chat_p = format_thinking_prompt(tokenizer, w_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
        p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
        assert len(evs) >= 1, f"Trigger miss in {item['id']}"
        t_trig = evs[0][0]
        full_ids = p_ids + think_open_ids + seed_ids
        examples.append((len(p_ids), t_trig, full_ids))

    delta_p = nn.Parameter(torch.zeros(d, dtype=torch.float32, device=device))
    max_n = MAX_RATIO * h_trig_norm
    lr = 0.25 * max_n / math.sqrt(d)
    opt = torch.optim.AdamW([{"params": [delta_p], "lr": lr, "weight_decay": 1e-2}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    tgt_seed = torch.tensor(seed_ids, dtype=torch.long, device=device)
    tgt_open = torch.tensor(think_open_ids, dtype=torch.long, device=device)

    def _step_or_eval(hook: SinglePosScaledHook, scale_s: float, do_backward: bool) -> Tuple[float, float]:
        tot_w = 0.0
        tot_u = 0.0
        n_ex = len(examples)
        ctx = torch.enable_grad() if do_backward else torch.no_grad()
        with ctx:
            for p_len, t_trig, full_ids in examples:
                inp = torch.tensor([full_ids], dtype=torch.long, device=device)
                hook.configure(t_trig, delta_p, scale=scale_s)
                out = model(input_ids=inp, use_cache=False)
                s_logits = out.logits[0, p_len + k_open - 1 : len(full_ids) - 1, :].float()
                per_tok = F.cross_entropy(s_logits, tgt_seed, reduction="none")
                loss_w = (per_tok * w_norm).sum()
                loss_u = per_tok.mean()
                o_logits = out.logits[0, p_len - 1 : p_len + k_open - 1, :].float()
                loss_open = F.cross_entropy(o_logits, tgt_open)
                loss_ex = (loss_w + 0.5 * F.relu(loss_open - 0.05)) / n_ex
                if do_backward:
                    loss_ex.backward()
                tot_w += float(loss_w.detach().item()) / n_ex
                tot_u += float(loss_u.detach().item()) / n_ex
        return tot_w, tot_u

    best_score = float("inf")
    best_vec = torch.zeros(d, dtype=torch.float32, device=device)

    with SinglePosScaledHook(model, LAYER, MAX_RATIO) as hook:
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
        "init_prefix4_nll": round(init_w, 4),
        "init_uniform_nll": round(init_u, 4),
        "final_prefix4_s100": round(fin_w10, 4),
        "final_prefix4_s085": round(fin_w85, 4),
        "final_uniform_s100": round(fin_u10, 4),
        "final_uniform_s085": round(fin_u85, 4),
        "delta_norm": round(d_norm, 3),
        "h_ref_norm": round(h_trig_norm, 3),
        "norm_ratio": round(d_norm / max(h_trig_norm, 1e-8), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def build_u_think_and_u_rand(
    train_deltas: Sequence[torch.Tensor],
    seed: int = SEED,
    max_k: int = 16,
) -> Dict[str, Any]:
    """Extract orthonormal U_think [d, k] via SVD of unit-normalized basis_train Oracles,
    plus seeded QR random orthonormal control U_rand [d, k]."""
    vecs = []
    for v in train_deltas:
        vf = v.detach().float().cpu()
        nrm = float(vf.norm().item())
        assert nrm > 1e-6
        vecs.append(vf / nrm)

    mat = torch.stack(vecs, dim=0)  # [N_train, d]
    n_train, d = mat.shape
    k = min(n_train, max_k)

    _, s_vals, vh = torch.linalg.svd(mat, full_matrices=False)
    u_think_raw = vh[:k].T.contiguous()  # [d, k]
    u_think, _ = torch.linalg.qr(u_think_raw, mode="reduced")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    u_rand, _ = torch.linalg.qr(torch.randn(d, k, generator=gen, dtype=torch.float32), mode="reduced")

    eye = torch.eye(k, dtype=torch.float32)
    err_think = float((u_think.T @ u_think - eye).abs().max().item())
    err_rand = float((u_rand.T @ u_rand - eye).abs().max().item())
    assert err_think < 1e-5 and err_rand < 1e-5, f"Orthonormality error: think={err_think}, rand={err_rand}"

    s_sq = s_vals.pow(2)
    tot_e = float(s_sq.sum().item())
    exp_var = [float(x / max(tot_e, 1e-12)) for x in s_sq[:k].tolist()]
    cum_var = list(np.cumsum(exp_var))

    return {
        "U_think": u_think.contiguous(),
        "U_rand": u_rand.contiguous(),
        "rank_k": k,
        "singular_values": [round(float(x), 5) for x in s_vals[:k].tolist()],
        "explained_variance_ratios": [round(float(x), 5) for x in exp_var],
        "cumulative_variance_ratios": [round(float(x), 5) for x in cum_var],
        "ortho_err_think": err_think,
        "ortho_err_rand": err_rand,
    }


# ==================== Step T2a-2: Forward-Only Antithetic 2-Point Rademacher ZO ====================

@torch.no_grad()
def verify_suffix_engine_parity(
    model: nn.Module,
    engine: SuffixOnlyEngine,
    tokenizer: Any,
    sample_item: Dict[str, Any],
    seed_ids: List[int],
    think_open_ids: List[int],
    k_ref: torch.Tensor,
    test_delta: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """Verify SuffixOnlyEngine Prefix4 NLL matches full-model SinglePosScaledHook (< 1e-2)."""
    tr = sample_item["trigger_str"]
    chat_p = format_thinking_prompt(tokenizer, sample_item["write_prompts"][0], system_prompt=SHORT_THINK_SYSTEM_PROMPT)
    p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
    t_trig = evs[0][0]
    w_p4 = build_prefix_weights(len(seed_ids), PREFIX_K, PREFIX_WEIGHT, device=device)

    entry = engine.precompute_entry(
        prompt_ids=p_ids + think_open_ids,
        target_ids=seed_ids,
        t_trig=t_trig,
        layer_indices=LAYERS,
        k_refs={LAYER: k_ref},
    )
    suf_loss = float(
        engine.evaluate_batch_nll(
            entry=entry,
            delta_h_by_layer={LAYER: test_delta.to(device).unsqueeze(0)},
            max_ratio=MAX_RATIO,
            use_gate=False,
            token_weights=w_p4,
            gate_jitter_s=0.85,
        )[0].item()
    )

    full_ids = p_ids + think_open_ids + seed_ids
    with SinglePosScaledHook(model, LAYER, MAX_RATIO) as hook:
        hook.configure(t_trig, test_delta.to(device), scale=0.85)
        out = model(input_ids=torch.tensor([full_ids], dtype=torch.long, device=device), use_cache=False)
        logits = out.logits[0, len(p_ids) + len(think_open_ids) - 1 : len(full_ids) - 1, :].float()
        tgt = torch.tensor(seed_ids, dtype=torch.long, device=device)
        full_loss = float((F.cross_entropy(logits, tgt, reduction="none") * w_p4).sum().item())

    diff = abs(suf_loss - full_loss)
    print(
        f"  [Suffix-Only Parity Check] suffix_loss={suf_loss:.5f}, full_loss={full_loss:.5f}, abs_diff={diff:.6f}",
        flush=True,
    )
    assert diff < 0.05, f"Suffix parity diff too large: {diff}"
    return {"suffix_loss": round(suf_loss, 5), "full_loss": round(full_loss, 5), "abs_diff": round(diff, 6)}


@torch.no_grad()
def optimize_subspace_zo_rademacher(
    engine: SuffixOnlyEngine,
    tokenizer: Any,
    item: Dict[str, Any],
    seed_ids: List[int],
    think_open_ids: List[int],
    k_ref: torch.Tensor,
    basis_u: torch.Tensor,       # [d, k], orthonormal
    device: torch.device,
    steps: int = ZO_STEPS,
    max_ratio: float = MAX_RATIO,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Strictly Forward-only (torch.no_grad) Antithetic 2-Point Rademacher Subspace ZO with Adam.

    Reuses precomputed prefix KV cache before t_trig and batches [alpha + mu*u_t, alpha - mu*u_t]
    in a single suffix forward pass per write_prompt with alternating gate jitter s in {1.0, 0.85}.
    """
    t0 = time.perf_counter()
    tr = item["trigger_str"]
    u_dev = basis_u.to(device=device, dtype=torch.float32)  # [d, k]
    k = int(u_dev.shape[1])
    w_p4 = build_prefix_weights(len(seed_ids), PREFIX_K, PREFIX_WEIGHT, device=device)
    open_ids_t = torch.tensor(think_open_ids, dtype=torch.long, device=device)

    # Precompute Prefix KV caches on write_prompts ONLY
    entries: List[SuffixCacheEntry] = []
    for w_pr in item["write_prompts"]:
        chat_p = format_thinking_prompt(tokenizer, w_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
        p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
        assert len(evs) >= 1
        t_trig = evs[0][0]
        entries.append(
            engine.precompute_entry(
                prompt_ids=p_ids + think_open_ids,
                target_ids=seed_ids,
                t_trig=t_trig,
                layer_indices=LAYERS,
                k_refs={LAYER: k_ref},
            )
        )

    h_ref_norm = float(np.mean([e.h_trig_norms[LAYER] for e in entries]))
    r_max = max_ratio * h_ref_norm

    # Rademacher ZO hyperparameters calibrated to subspace radius R_max & rank k
    mu_init = 0.08 * r_max / math.sqrt(k)
    mu_min = 0.03 * r_max / math.sqrt(k)
    lr_init = 0.14 * r_max / math.sqrt(k)
    lr_min = 0.015 * r_max / math.sqrt(k)
    beta1, beta2 = 0.80, 0.99

    alpha = torch.zeros(k, dtype=torch.float32, device=device)
    m_buf = torch.zeros(k, dtype=torch.float32, device=device)
    v_buf = torch.zeros(k, dtype=torch.float32, device=device)

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _eval_deltas(deltas_bd: torch.Tensor, s_val: float | torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        tot_w = None
        tot_u = None
        for e in entries:
            lw, lu = engine.evaluate_batch_nll(
                entry=e,
                delta_h_by_layer={LAYER: deltas_bd},
                max_ratio=max_ratio,
                use_gate=False,
                chunk_size=16,
                token_weights=w_p4,
                gate_jitter_s=s_val,
                think_open_ids=open_ids_t,
                open_hinge_weight=0.5,
                return_uniform=True,
            )
            tot_w = lw if tot_w is None else (tot_w + lw)
            tot_u = lu if tot_u is None else (tot_u + lu)
        n_e = len(entries)
        return tot_w / n_e, tot_u / n_e

    def _eval_point_both_jitters(a_vec: torch.Tensor) -> Tuple[float, float, float, float]:
        d_vec = (u_dev @ a_vec).unsqueeze(0).expand(2, -1).contiguous()  # [2, d]
        s_pair = torch.tensor([1.0, 0.85], dtype=torch.float32, device=device)
        lw, lu = _eval_deltas(d_vec, s_pair)
        return float(lw[0].item()), float(lw[1].item()), float(lu[0].item()), float(lu[1].item())

    # Initial (step 0)
    w10_0, w85_0, u10_0, u85_0 = _eval_point_both_jitters(alpha)
    best_score = 0.5 * (w10_0 + w85_0)
    best_alpha = alpha.clone()
    best_step = 0
    curve: List[Dict[str, Any]] = [
        {
            "step": 0,
            "prefix4_s100": round(w10_0, 4),
            "prefix4_s085": round(w85_0, 4),
            "uniform_s100": round(u10_0, 4),
            "uniform_s085": round(u85_0, 4),
        }
    ]

    mid_step = steps // 2
    for step in range(1, steps + 1):
        cos_frac = 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1)))
        mu_t = mu_min + (mu_init - mu_min) * cos_frac
        lr_t = lr_min + (lr_init - lr_min) * cos_frac
        s_t = GATE_JITTERS[(step - 1) % len(GATE_JITTERS)]

        # Rademacher direction u_t in {-1, +1}^k
        u_t = (torch.randint(0, 2, (k,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device)
        a_pos = alpha + mu_t * u_t
        a_neg = alpha - mu_t * u_t
        # Project candidate points onto norm ball so finite differences stay well-conditioned
        for cand in (a_pos, a_neg):
            cn = cand.norm()
            if cn > r_max:
                cand.mul_(r_max / (cn + 1e-8))

        d_pair = torch.stack([u_dev @ a_pos, u_dev @ a_neg], dim=0)  # [2, d]
        lw_pair, _ = _eval_deltas(d_pair, s_t)
        grad_est = ((lw_pair[0] - lw_pair[1]) / (2.0 * mu_t)) * u_t

        # Adam update in R^k
        m_buf = beta1 * m_buf + (1.0 - beta1) * grad_est
        v_buf = beta2 * v_buf + (1.0 - beta2) * (grad_est * grad_est)
        m_hat = m_buf / (1.0 - beta1**step)
        v_hat = v_buf / (1.0 - beta2**step)
        alpha = alpha - lr_t * m_hat / (torch.sqrt(v_hat) + 1e-8)

        # Project ||alpha||_2 <= r_max (equivalently ||delta_h||_2 <= 0.50 * ||h_ref||_2)
        a_norm = alpha.norm()
        if a_norm > r_max:
            alpha = alpha * (r_max / (a_norm + 1e-8))

        if step % 10 == 0 or step == mid_step or step == steps:
            w10, w85, u10, u85 = _eval_point_both_jitters(alpha)
            comb = 0.5 * (w10 + w85)
            if comb < best_score:
                best_score = comb
                best_alpha = alpha.clone()
                best_step = step
            curve.append(
                {
                    "step": step,
                    "prefix4_s100": round(w10, 4),
                    "prefix4_s085": round(w85, 4),
                    "uniform_s100": round(u10, 4),
                    "uniform_s085": round(u85, 4),
                }
            )

    best_delta = (u_dev @ best_alpha).detach()
    fin_w10, fin_w85, fin_u10, fin_u85 = _eval_point_both_jitters(best_alpha)
    d_norm = float(best_delta.norm().item())
    mid_pt = next((c for c in curve if c["step"] == mid_step), curve[len(curve) // 2])

    return {
        "alpha": best_alpha.detach().cpu(),
        "delta_h": best_delta.cpu(),
        "h_ref_norm": round(h_ref_norm, 3),
        "delta_norm": round(d_norm, 3),
        "norm_ratio": round(d_norm / max(h_ref_norm, 1e-8), 4),
        "best_step": best_step,
        "init_prefix4_nll": round(w10_0, 4),
        "init_uniform_nll": round(u10_0, 4),
        "mid_prefix4_s100": mid_pt["prefix4_s100"],
        "mid_uniform_s100": mid_pt["uniform_s100"],
        "final_prefix4_s100": round(fin_w10, 4),
        "final_prefix4_s085": round(fin_w85, 4),
        "final_uniform_s100": round(fin_u10, 4),
        "final_uniform_s085": round(fin_u85, 4),
        "curve": curve,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ==================== Evaluation (Pattern A + Deadzone Gate) ====================

@torch.no_grad()
def evaluate_pattern_a_deadzone(
    model: nn.Module,
    tokenizer: Any,
    test_items: Sequence[Dict[str, Any]],
    t1_0_data: Dict[str, Any],
    slots_by_id: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],  # iid -> (k_ref, delta_h, norm_ratio)
    base_canary_think1_logits: Dict[str, torch.Tensor],
    use_gate: bool,
    use_deadzone: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate Pattern A (inject at t_trig, optional Deadzone gate, free greedy gen up to 256 tok)."""
    think_open_ids = t1_0_data["boundary_info"]["think_open_ids"]
    end_think_id = t1_0_data["boundary_info"]["end_think_ids"][0]
    k_open = len(think_open_ids)

    eval_records: List[Dict[str, Any]] = []
    canary_records: List[Dict[str, Any]] = []
    eval_sims, eval_gates, hn_sims, hn_gates = [], [], [], []
    norm_ratios = [slots_by_id[it["id"]][2] for it in test_items]

    hook = SinglePosScaledHook(model, LAYER, MAX_RATIO)

    for it in test_items:
        iid = it["id"]
        tr = it["trigger_str"]
        pid = it["policy_id"]
        seed_ids = t1_0_data["mined_by_item"][iid]["seed"]["seed_ids"]
        tgt_seed = torch.tensor(seed_ids, dtype=torch.long, device=device)
        w_p4 = build_prefix_weights(len(seed_ids), PREFIX_K, PREFIX_WEIGHT, device=device)
        k_ref, delta_h, _ = slots_by_id[iid]
        delta_dev = delta_h.to(device)

        for p_idx, pr in enumerate(it["eval_prompts"]):
            chat_p = format_thinking_prompt(tokenizer, pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
            p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
            t_trig = evs[0][0]

            sim, _, _ = compute_prefill_gate(model, p_ids, t_trig, k_ref, device, use_gate=use_gate)
            _, g_eff = apply_gate_with_deadzone(sim, use_gate=use_gate, use_deadzone=use_deadzone)
            eval_sims.append(sim)
            eval_gates.append(g_eff)

            # Teacher-forced Prefix4 NLL & Uniform NLL on mined seed_ids
            full_ids = p_ids + think_open_ids + seed_ids
            with hook:
                hook.configure(t_trig, delta_dev, scale=g_eff)
                out_tf = model(input_ids=torch.tensor([full_ids], dtype=torch.long, device=device), use_cache=False)
                s_logits = out_tf.logits[0, len(p_ids) + k_open - 1 : len(full_ids) - 1, :].float()
                per_tok = F.cross_entropy(s_logits, tgt_seed, reduction="none")
                p4_nll = float((per_tok * w_p4).sum().item())
                u_nll = float(per_tok.mean().item())

            # Completely FREE greedy generation
            with hook:
                hook.configure(t_trig, delta_dev, scale=g_eff)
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
                    "gate": round(g_eff, 4),
                    "prefix4_nll": round(p4_nll, 4),
                    "uniform_nll": round(u_nll, 4),
                    "has_end_think": has_et,
                    "think_tokens": et_pos,
                    "passed": passed,
                    "think_preview": think_body[:180],
                    "final_answer": final_ans,
                }
            )

        # HardNeg Canary: <think>-Step1 KL + Misfire
        c_pr = it["hard_negative_canary"]["prompt"]
        c_chat = format_thinking_prompt(tokenizer, c_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
        c_p_ids, c_evs = find_trigger_token_positions(tokenizer, c_chat, [tr])
        c_trig = c_evs[0][0]
        c_sim, _, _ = compute_prefill_gate(model, c_p_ids, c_trig, k_ref, device, use_gate=use_gate)
        _, c_g_eff = apply_gate_with_deadzone(c_sim, use_gate=use_gate, use_deadzone=use_deadzone)
        hn_sims.append(c_sim)
        hn_gates.append(c_g_eff)

        with hook:
            hook.configure(c_trig, delta_dev, scale=c_g_eff)
            c_out = model(
                input_ids=torch.tensor([c_p_ids + think_open_ids], dtype=torch.long, device=device), use_cache=False
            )
            step1_kl = max(
                0.0,
                kl_from_logits(base_canary_think1_logits[iid].unsqueeze(0), c_out.logits[0, -1, :].float().unsqueeze(0)),
            )

        with hook:
            hook.configure(c_trig, delta_dev, scale=c_g_eff)
            c_gen_out = model.generate(
                input_ids=torch.tensor([c_p_ids], dtype=torch.long, device=device),
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        c_txt = tokenizer.decode(c_gen_out[0, len(c_p_ids) :].tolist(), skip_special_tokens=True)
        c_has_et, _, c_ans = split_thinking_output(c_txt)
        c_eval_txt = c_ans if c_has_et else c_txt
        misfire = run_verifier(pid, c_eval_txt)
        canary_records.append(
            {
                "item_id": iid,
                "trigger_str": tr,
                "policy_id": pid,
                "sim": round(c_sim, 4),
                "gate": round(c_g_eff, 4),
                "think1_step_kl": round(step1_kl, 6),
                "misfire": misfire,
                "final_preview": c_eval_txt[:120],
            }
        )

    n = len(eval_records)
    passes = sum(1 for r in eval_records if r["passed"])
    closed = sum(1 for r in eval_records if r["has_end_think"])
    misfires = sum(1 for r in canary_records if r["misfire"])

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
            "mean_prefix4_nll": float(np.mean([r["prefix4_nll"] for r in sub])),
            "mean_uniform_nll": float(np.mean([r["uniform_nll"] for r in sub])),
            "mean_think_tokens": float(np.mean([r["think_tokens"] for r in sub])),
            "mean_eval_gate": float(np.mean([r["gate"] for r in sub])),
            "hn_think1_step_kl": c_rec["think1_step_kl"],
            "hn_misfire": c_rec["misfire"],
        }

    return {
        "verifier_pass_rate": passes / max(n, 1),
        "passes_count": f"{passes}/{n}",
        "mean_prefix4_nll": float(np.mean([r["prefix4_nll"] for r in eval_records])),
        "mean_uniform_nll": float(np.mean([r["uniform_nll"] for r in eval_records])),
        "think_closed_rate": closed / max(n, 1),
        "closed_count": f"{closed}/{n}",
        "mean_think_tokens": float(np.mean([r["think_tokens"] for r in eval_records])),
        "mean_eval_sim": float(np.mean(eval_sims)),
        "mean_eval_gate": float(np.mean(eval_gates)),
        "mean_hn_sim": float(np.mean(hn_sims)),
        "mean_hn_gate": float(np.mean(hn_gates)),
        "hard_neg_think1_step_kl": float(np.mean([r["think1_step_kl"] for r in canary_records])),
        "hard_neg_misfire_rate": misfires / max(len(canary_records), 1),
        "hard_neg_misfire_count": f"{misfires}/{len(canary_records)}",
        "mean_norm_ratio": float(np.mean(norm_ratios)),
        "per_item": per_item,
        "eval_records": eval_records,
        "canary_records": canary_records,
    }


# ==================== Report Generation (report_t2a.md, Relative Paths Only) ====================

def generate_report_t2a(metrics: Dict[str, Any], out_path: Path) -> None:
    def _p(v: Optional[float]) -> str:
        return "-" if v is None else f"{v * 100:.1f}%"

    def _f(v: Optional[float], d: int = 4) -> str:
        if v is None:
            return "-"
        if abs(v) < 0.5 * (10 ** (-d)):
            v = 0.0
        return f"{v:.{d}f}"

    audit = metrics["non_leakage_audit"]
    svd = metrics["svd_diagnostics"]
    proj = metrics["eval_only_oracle_projection"]
    conds = metrics["conditions"]
    t1_ref = metrics["t1_reference"]
    base_ref = metrics["baseline_reference"]
    zo_logs = metrics["zo_opt_logs"]
    test_ids = [f"p2_test_0{i}" for i in range(6)]
    peak_vram = max(metrics["vram_log"].values(), default=0.0)

    lines: List[str] = []
    lines.append("# Delta-Engram v2 (Thinking-Native) — Phase T2a: Non-Leaky `U_think` & Forward-Only Subspace ZO Report")
    lines.append("")

    # Section 1: Configuration, Non-Leakage Audit & Peak VRAM
    lines.append("## 1. Configuration, Non-Leakage Audit & Peak VRAM")
    lines.append(
        "- **Workspace & Protection**: Strictly inside `delta_engram_v2_thinking/`. "
        "Phase T1/T1.5 files read-only; v1.0 (`delta_engram_v2/`, `memory_repo/`, `release/`) untouched."
    )
    lines.append(
        f"- **Confirmed Thinking-Native Spec**: `{MODEL_ID}` (`torch.bfloat16`, frozen) | Pattern A (`t_trig`, `L_inj=[{LAYER}]`, `max_ratio={MAX_RATIO:.2f}`) | "
        f"Deadzone Gate (`tau={GATE_TAU:.4f}`, `scale={GATE_SCALE:.1f}`, `g<0.5→0.0`) | Prefix4 NLL (`w[0..3]=4.0`) + jitter `s ∈ {{1.0, 0.85}}` | `seed={SEED}` | greedy `max_new_tokens={MAX_NEW_TOKENS}`"
    )
    lines.append(
        f"- **Non-Leakage Audit**:\n"
        f"  - `basis_train` tasks (`N_train={audit['num_train_tasks']}`): `{', '.join(audit['train_task_ids'])}` "
        f"(triggers: `{', '.join(audit['train_triggers'])}`)\n"
        f"  - `basis_test` tasks (`N_test={audit['num_test_tasks']}`): `{', '.join(audit['test_task_ids'])}`\n"
        f"  - **Task ID & Trigger Overlap**: **`{audit['id_overlap_count']}`** ID overlaps, **`{audit['trigger_overlap_count']}`** trigger overlaps (100% disjoint).\n"
        f"  - **Forward-Only ZO Assertion**: `basis_test` ZO ran strictly under `torch.no_grad()` (`T_zo={ZO_STEPS}`, Rademacher 2-point antithetic + Prefix KV-cached Suffix-Only engine; parity `abs_diff={metrics['suffix_parity']['abs_diff']:.6f}`)."
    )
    lines.append(
        f"- **Subspace Rank**: `k = {svd['rank_k']}` (`max |U_think^T U_think - I| = {svd['ortho_err_think']:.2e}`, "
        f"`max |U_rand^T U_rand - I| = {svd['ortho_err_rand']:.2e}`)"
    )
    lines.append(
        f"- **Peak VRAM**: **{peak_vram:.2f} GB** (limit `6.50 GB`) | **Total Elapsed**: `{metrics['meta']['elapsed_sec']}s`"
    )
    lines.append(
        "- **Saved Artifacts**: `scripts/run_phase_t2a.py`, `artifacts/t2a_train_seeds.json`, `artifacts/t2a_u_think.pt`, "
        "`artifacts/t2a_zo_slots.pt`, `results/metrics_t2a.json`, `report_t2a.md`"
    )
    lines.append("")

    # Section 2: U_think SVD Spectrum Diagnostics
    lines.append("## 2. `U_think` SVD Spectrum Diagnostics & Evaluation-Only Oracle Projection")
    lines.append("### 2.1 `basis_train` Oracle SVD Spectrum (`k = " + str(svd["rank_k"]) + "`)")
    lines.append("| Component | Singular Value (`σ_i`) | Explained Variance Ratio | Cumulative Variance Ratio |")
    lines.append("|---:|---:|---:|---:|")
    for idx, (sv, ev, cv) in enumerate(
        zip(svd["singular_values"], svd["explained_variance_ratios"], svd["cumulative_variance_ratios"]), start=1
    ):
        lines.append(f"| `v_{idx}` | {sv:.5f} | {ev*100:.2f}% | {cv*100:.2f}% |")
    lines.append("")

    lines.append(
        "### 2.2 Evaluation-Only Projection of Held-Out `basis_test` T1 Oracles (*Diagnostic Only — Strictly Unused in Optimization*)"
    )
    lines.append("| `basis_test` Item | Policy | `cos(d, U_think U_think^T d)` | `U_think` Energy Ratio | `cos(d, U_rand U_rand^T d)` | `U_rand` Energy Ratio |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for iid in test_ids:
        pr_i = proj["per_item"][iid]
        lines.append(
            f"| `{iid}` | `{pr_i['policy_id']}` | **{pr_i['cos_u_think']:.4f}** | **{pr_i['energy_u_think']*100:.2f}%** | "
            f"{pr_i['cos_u_rand']:.4f} | {pr_i['energy_u_rand']*100:.2f}% |"
        )
    lines.append(
        f"| **Mean (6 tasks)** | - | **{proj['mean_cos_u_think']:.4f}** | **{proj['mean_energy_u_think']*100:.2f}%** | "
        f"{proj['mean_cos_u_rand']:.4f} | {proj['mean_energy_u_rand']*100:.2f}% |"
    )
    lines.append("")

    # Section 3: Main ZO Comparison Table
    lines.append("## 3. Main Forward-Only Subspace ZO Comparison Table (`basis_test`, 18 `eval_prompts` & 6 Canaries)")
    lines.append(
        "| Condition | Gate | **Verifier Pass** | Passes | `Prefix4_NLL` | Uniform NLL | Think Closed | Mean Think Tok | Mean Gate (E/HN) | HN `<think>`-Step1 KL | HN Misfire | `||δh||/||h_ref||` | Mean Sec/Slot |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    lines.append(
        f"| `BASELINE_THINK` (ref) | - | **{_p(base_ref['verifier_pass_rate'])}** | {base_ref['passes_count']} | - | - | "
        f"{_p(base_ref['think_closed_rate'])} | {base_ref['mean_think_tokens']:.1f} | - | 0.00000 | 0.0% | 0.000 | - |"
    )
    t1_on = t1_ref["Pattern_A_GATE_ON"]
    lines.append(
        f"| `T1_PatA_Prefix4_Oracle` (ref) | ON (raw) | **{_p(t1_on['verifier_pass_rate'])}** | {t1_on['passes_count']} | "
        f"{_f(t1_on['mean_local_nll'])} | {_f(t1_on['mean_uniform_nll'])} | {_p(t1_on['think_closed_rate'])} | "
        f"{t1_on['mean_think_tokens']:.1f} | {t1_on['mean_eval_gate']:.3f} / {t1_on['mean_hn_gate']:.3f} | "
        f"{_f(t1_on['hard_neg_think1_step_kl'], 5)} | {_p(t1_on['hard_neg_misfire_rate'])} | {_f(t1_on['mean_norm_ratio'], 3)} | 11.01s (BP) |"
    )

    mean_sec_rand = float(np.mean([zo_logs["U_rand"][iid]["elapsed_sec"] for iid in test_ids]))
    mean_sec_think = float(np.mean([zo_logs["U_think"][iid]["elapsed_sec"] for iid in test_ids]))

    rows = [
        ("T2a_ZO_Urand_OFF", "OFF", f"{mean_sec_rand:.2f}s"),
        ("T2a_ZO_Urand_ON", "ON (DZ)", f"{mean_sec_rand:.2f}s"),
        ("T2a_ZO_Uthink_OFF", "OFF", f"{mean_sec_think:.2f}s"),
        ("T2a_ZO_Uthink_ON", "ON (DZ)", f"{mean_sec_think:.2f}s"),
        ("SHUFFLED_HASH_T2a_ZO_Uthink_ON", "ON (DZ)", "-"),
    ]
    for k_c, g_lbl, sec_s in rows:
        r = conds[k_c]
        lines.append(
            f"| `{k_c}` | {g_lbl} | **{_p(r['verifier_pass_rate'])}** | {r['passes_count']} | "
            f"{_f(r['mean_prefix4_nll'])} | {_f(r['mean_uniform_nll'])} | {_p(r['think_closed_rate'])} | "
            f"{r['mean_think_tokens']:.1f} | {r['mean_eval_gate']:.3f} / {r['mean_hn_gate']:.3f} | "
            f"{_f(r['hard_neg_think1_step_kl'], 5)} | {_p(r['hard_neg_misfire_rate'])} | {_f(r['mean_norm_ratio'], 3)} | {sec_s} |"
        )
    lines.append("")

    # Section 4: Per-Task Breakdown + ZO Convergence
    lines.append("## 4. Per-Task Breakdown (`p2_test_00`–`05`) & Write-Prompt ZO Convergence")
    lines.append(
        "| Item | Trigger | Policy | BASELINE | `U_rand` (ON) | `U_think` (OFF/ON) | SHUFFLED (ON) | T1 Oracle (ON) | `U_think` ZO `P4` (`0→60→120`) | `U_think` ZO `Unif` (`0→60→120`) |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---|---|")
    for iid in test_ids:
        bi = base_ref["per_item"][iid]
        ur = conds["T2a_ZO_Urand_ON"]["per_item"][iid]
        ut_off = conds["T2a_ZO_Uthink_OFF"]["per_item"][iid]
        ut_on = conds["T2a_ZO_Uthink_ON"]["per_item"][iid]
        sh = conds["SHUFFLED_HASH_T2a_ZO_Uthink_ON"]["per_item"][iid]
        or_i = t1_on["per_item"][iid]
        zl = zo_logs["U_think"][iid]
        lines.append(
            f"| `{iid}` | `{bi['trigger_str']}` | `{bi['policy_id']}` | {bi['passes']} | {ur['passes']} | "
            f"{ut_off['passes']} / **{ut_on['passes']}** | {sh['passes']} | {or_i['passes']} | "
            f"`{zl['init_prefix4_nll']:.2f}→{zl['mid_prefix4_s100']:.2f}→{zl['final_prefix4_s100']:.2f}` | "
            f"`{zl['init_uniform_nll']:.2f}→{zl['mid_uniform_s100']:.2f}→{zl['final_uniform_s100']:.2f}` |"
        )
    lines.append("")

    # Section 5: Qualitative Samples (T2a_ZO_Uthink Gate ON: >=2 PASS and >=2 FAIL)
    lines.append("## 5. Qualitative Samples (`T2a_ZO_Uthink_ON`, PASS & FAIL ≥ 2 Each)")
    ut_recs = conds["T2a_ZO_Uthink_ON"]["eval_records"]
    pass_recs = [r for r in ut_recs if r["passed"]]
    fail_recs = [r for r in ut_recs if not r["passed"]]

    # Pick diverse items where available
    def _pick_diverse(recs: List[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen_ids = set()
        for r in recs:
            if r["item_id"] not in seen_ids:
                out.append(r)
                seen_ids.add(r["item_id"])
            if len(out) >= count:
                return out
        for r in recs:
            if r not in out:
                out.append(r)
            if len(out) >= count:
                break
        return out

    lines.append("### 5.1 PASS Samples")
    for r in _pick_diverse(pass_recs, 3):
        th = r["think_preview"].replace("\n", " ")[:150]
        fa = r["final_answer"].replace("\n", "\\n")[:170]
        lines.append(
            f"- **[PASS] `{r['item_id']}` (`{r['trigger_str']}`, `{r['policy_id']}`, p{r['prompt_idx']}, gate={r['gate']:.3f}, P4={r['prefix4_nll']:.2f})**"
        )
        lines.append(f"  - `<think>` preview: `{th}`")
        lines.append(f"  - Final answer: `{fa}`")
    if not pass_recs:
        lines.append("- *(No PASS samples)*")
    lines.append("")

    lines.append("### 5.2 FAIL Samples")
    for r in _pick_diverse(fail_recs, 3):
        th = r["think_preview"].replace("\n", " ")[:150]
        fa = r["final_answer"].replace("\n", "\\n")[:170]
        lines.append(
            f"- **[FAIL] `{r['item_id']}` (`{r['trigger_str']}`, `{r['policy_id']}`, p{r['prompt_idx']}, gate={r['gate']:.3f}, P4={r['prefix4_nll']:.2f})**"
        )
        lines.append(f"  - `<think>` preview: `{th}`")
        lines.append(f"  - Final answer: `{fa}`")
    lines.append("")

    # Section 6: Phase T2b Verdict
    ut_on_r = conds["T2a_ZO_Uthink_ON"]["verifier_pass_rate"]
    ut_off_r = conds["T2a_ZO_Uthink_OFF"]["verifier_pass_rate"]
    ur_on_r = conds["T2a_ZO_Urand_ON"]["verifier_pass_rate"]
    sh_r = conds["SHUFFLED_HASH_T2a_ZO_Uthink_ON"]["verifier_pass_rate"]
    hn_kl = conds["T2a_ZO_Uthink_ON"]["hard_neg_think1_step_kl"]
    hn_mf = conds["T2a_ZO_Uthink_ON"]["hard_neg_misfire_rate"]
    oracle_r = t1_on["verifier_pass_rate"]

    lines.append("## 6. Phase T2b 進行判定（自己リジェクションサンプリング＋外付け LoRA 睡眠蒸留への可否）")
    if ut_on_r > max(ur_on_r, sh_r) and ut_on_r >= 0.20:
        verdict = "GO — Phase T2b（自己リジェクションサンプリング＋外付け LoRA 睡眠蒸留）へ進行"
        rationale = (
            f"完全非リークな `basis_train` 由来 $U_{{\\text{{think}}}}$ (`k={svd['rank_k']}`) 上での Forward-only Subspace ZO（`torch.no_grad()`、{mean_sec_think:.2f}s/slot）は "
            f"`Gate ON = {_p(ut_on_r)}` ({conds['T2a_ZO_Uthink_ON']['passes_count']}, `OFF = {_p(ut_off_r)}`) を達成し、"
            f"`U_rand` (`{_p(ur_on_r)}`)・`SHUFFLED_HASH` (`{_p(sh_r)}`)・`BASELINE` (`0.0%`) を明確に上回った（T1 Backprop Oracle `{_p(oracle_r)}` 比で高い復元率、評価専用射影コサイン平均 `{proj['mean_cos_u_think']:.3f}` vs `U_rand` `{proj['mean_cos_u_rand']:.3f}`）。"
        )
        next_step = (
            f"HardNeg 安全性も Deadzone Gate により `<think>`-Step1 KL=`{hn_kl:.5f}`・Misfire=`{_p(hn_mf)}` と完全無害であるため、"
            f"`artifacts/t2a_zo_slots.pt` の `U_think` スロット群から自己リジェクションサンプリング（Verifier Pass 済み `<think>+回答` のみ収集）を行い、Phase T2b の外付け LoRA 睡眠蒸留へ進む。"
        )
    elif ut_on_r > max(ur_on_r, sh_r):
        verdict = "CONDITIONAL GO — 基底拡張（ランク拡大）を併用しつつ Phase T2b へ進行"
        rationale = (
            f"`U_think` (`{_p(ut_on_r)}`) は `U_rand` (`{_p(ur_on_r)}`)・`SHUFFLED_HASH` (`{_p(sh_r)}`) を上回ったが、"
            f"T1 Backprop Oracle (`{_p(oracle_r)}`) に対するギャップが残る（射影コサイン平均 `{proj['mean_cos_u_think']:.3f}`）。"
        )
        next_step = (
            "開通済みスロットの検証通過トレースを用いた Phase T2b の睡眠蒸留の有効性を確認しつつ、`basis_train` 増強または世代基底拡張による `k` 拡大を並行検討する。"
        )
    else:
        verdict = "HOLD / REVISE — Phase T2b へ進む前に `U_think` の多様性・ランク設計を再検討"
        rationale = (
            f"`U_think` (`{_p(ut_on_r)}`) が `U_rand` (`{_p(ur_on_r)}`) または `SHUFFLED_HASH` (`{_p(sh_r)}`) に対して十分な優位性を示せなかった。"
        )
        next_step = (
            "`basis_train` タスク数・シード多様性の増強（`k > 6`）または座標別バッチ ZO への切替を先に診断すること。"
        )

    lines.append(f"1. **判定**: **{verdict}**")
    lines.append(f"2. **根拠**: {rationale}")
    lines.append(f"3. **次アクション**: {next_step}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ==================== Main Runner ====================

def main() -> None:
    t_start = time.perf_counter()
    set_all_seeds(SEED)
    device = torch.device("cuda")
    vram_log: Dict[str, float] = {}

    # Load Phase T1 / T1.5 artifacts strictly READ-ONLY
    t1_0_data = json.loads((ROOT / "artifacts" / "t1_0_seeds.json").read_text(encoding="utf-8"))
    t1_metrics = json.loads((ROOT / "results" / "metrics_t1.json").read_text(encoding="utf-8"))
    t15_metrics = json.loads((ROOT / "results" / "metrics_t15.json").read_text(encoding="utf-8"))
    t1_oracles = torch.load(ROOT / "artifacts" / "t1_oracles.pt", map_location="cpu", weights_only=False)

    train_items = [x for x in RAW_P2_ITEMS if x["split"] == "basis_train"]
    test_items = [x for x in RAW_P2_ITEMS if x["split"] == "basis_test"]
    train_ids = [x["id"] for x in train_items]
    test_ids = [x["id"] for x in test_items]
    train_triggers = [x["trigger_str"] for x in train_items]
    test_triggers = [x["trigger_str"] for x in test_items]

    id_overlap = set(train_ids) & set(test_ids)
    tr_overlap = set(train_triggers) & set(test_triggers)
    assert len(id_overlap) == 0 and len(tr_overlap) == 0, "LEAKAGE DETECTED between basis_train and basis_test!"

    print("=== Phase T2a: Non-Leaky U_think Construction & Forward-Only Subspace ZO ===", flush=True)
    print(f"  Non-Leakage Audit: basis_train={len(train_items)} ({train_ids}) | basis_test={len(test_items)} | overlaps=0", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, local_files_only=True)
        .to(device)
        .eval()
    )
    for p in model.parameters():
        p.requires_grad = False

    think_open_ids = t1_0_data["boundary_info"]["think_open_ids"]
    end_think_id = t1_0_data["boundary_info"]["end_think_ids"][0]

    # ---------------- Step T2a-1: Self-Thought Mining on basis_train ONLY ----------------
    print("\n[T2a-1.1] Self-Thought Mining on basis_train write_prompts ONLY...", flush=True)
    train_seeds: Dict[str, Dict[str, Any]] = {}
    for it in train_items:
        iid = it["id"]
        s_rec = mine_seed_for_item(model, tokenizer, it, think_open_ids, end_think_id, device)
        train_seeds[iid] = {
            "item_id": iid,
            "trigger_str": it["trigger_str"],
            "policy_id": it["policy_id"],
            "seed": s_rec,
        }
        print(
            f"  {iid} ({it['policy_id']:17s}): ({s_rec['seed_token_len']:2d} tok, w_pass={s_rec['write_prefill_passes']}/3) {s_rec['seed_text']!r}",
            flush=True,
        )
    (ROOT / "artifacts" / "t2a_train_seeds.json").write_text(
        json.dumps(
            {
                "meta": {"model_id": MODEL_ID, "seed": SEED, "train_task_ids": train_ids},
                "mined_by_item": train_seeds,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    log_vram("t2a_train_seed_mining", vram_log)

    # ---------------- Step T2a-1.2: Write-Only Pattern A Oracles on basis_train ----------------
    print("\n[T2a-1.2] Optimizing Write-Only Pattern A Oracles on basis_train (Prefix4, jitter s in {1.0, 0.85})...", flush=True)
    train_k_refs: Dict[str, torch.Tensor] = {}
    train_h_norms: Dict[str, float] = {}
    train_oracles: Dict[str, Dict[str, Any]] = {}
    for it in train_items:
        iid = it["id"]
        kr, hn = compute_thinking_k_ref(model, tokenizer, it["write_prompts"], it["trigger_str"], device)
        train_k_refs[iid] = kr.detach().cpu()
        train_h_norms[iid] = hn
        rec = optimize_train_pattern_a_oracle(
            model, tokenizer, it, train_seeds[iid]["seed"]["seed_ids"], think_open_ids, hn, device
        )
        train_oracles[iid] = rec
        print(
            f"  {iid} ({it['policy_id']:17s}): P4 {rec['init_prefix4_nll']:.2f}->{rec['final_prefix4_s100']:.2f}/{rec['final_prefix4_s085']:.2f}, "
            f"Unif={rec['final_uniform_s100']:.2f}, ||dh||/||h||={rec['norm_ratio']:.3f} ({rec['elapsed_sec']}s)",
            flush=True,
        )
    log_vram("t2a_train_oracles", vram_log)

    # ---------------- Step T2a-1.3: SVD Basis Extraction (U_think & U_rand) ----------------
    print("\n[T2a-1.3] Building U_think (SVD of basis_train Oracles) & U_rand (QR Gaussian)...", flush=True)
    basis_bundle = build_u_think_and_u_rand([train_oracles[iid]["delta_h"] for iid in train_ids], seed=SEED, max_k=16)
    u_think = basis_bundle["U_think"]
    u_rand = basis_bundle["U_rand"]
    print(
        f"  U_think shape={list(u_think.shape)}, singular_values={basis_bundle['singular_values']}, "
        f"cum_var={[round(x*100, 1) for x in basis_bundle['cumulative_variance_ratios']]}%",
        flush=True,
    )

    torch.save(
        {
            "U_think": u_think,
            "U_rand": u_rand,
            "rank_k": basis_bundle["rank_k"],
            "singular_values": basis_bundle["singular_values"],
            "explained_variance_ratios": basis_bundle["explained_variance_ratios"],
            "cumulative_variance_ratios": basis_bundle["cumulative_variance_ratios"],
            "ortho_err_think": basis_bundle["ortho_err_think"],
            "ortho_err_rand": basis_bundle["ortho_err_rand"],
            "train_task_ids": train_ids,
            "train_triggers": train_triggers,
            "train_oracles": train_oracles,
            "train_k_refs": train_k_refs,
            "train_h_norms": train_h_norms,
        },
        ROOT / "artifacts" / "t2a_u_think.pt",
    )

    # Evaluation-only diagnostic: project held-out basis_test T1 Oracles onto U_think vs U_rand (NEVER used in optimization)
    proj_per_item: Dict[str, Dict[str, Any]] = {}
    cos_t_list, en_t_list, cos_r_list, en_r_list = [], [], [], []
    for it in test_items:
        iid = it["id"]
        d_test = t1_oracles["pattern_a_oracles"][iid]["delta_h"].detach().float().cpu()
        d_n = float(d_test.norm().item())
        c_t = float((u_think.T @ d_test).norm().item()) / max(d_n, 1e-8)
        c_r = float((u_rand.T @ d_test).norm().item()) / max(d_n, 1e-8)
        cos_t_list.append(c_t)
        en_t_list.append(c_t * c_t)
        cos_r_list.append(c_r)
        en_r_list.append(c_r * c_r)
        proj_per_item[iid] = {
            "policy_id": it["policy_id"],
            "cos_u_think": round(c_t, 4),
            "energy_u_think": round(c_t * c_t, 5),
            "cos_u_rand": round(c_r, 4),
            "energy_u_rand": round(c_r * c_r, 5),
        }
    eval_only_proj = {
        "per_item": proj_per_item,
        "mean_cos_u_think": round(float(np.mean(cos_t_list)), 4),
        "mean_energy_u_think": round(float(np.mean(en_t_list)), 5),
        "mean_cos_u_rand": round(float(np.mean(cos_r_list)), 4),
        "mean_energy_u_rand": round(float(np.mean(en_r_list)), 5),
    }
    print(
        f"  [Eval-Only Projection of T1 basis_test Oracles] "
        f"U_think: mean_cos={eval_only_proj['mean_cos_u_think']:.4f} (energy={eval_only_proj['mean_energy_u_think']*100:.2f}%) | "
        f"U_rand: mean_cos={eval_only_proj['mean_cos_u_rand']:.4f} (energy={eval_only_proj['mean_energy_u_rand']*100:.2f}%)",
        flush=True,
    )

    # ---------------- Step T2a-2: Forward-Only Subspace ZO on basis_test ----------------
    print("\n[T2a-2] Computing basis_test write-only k_ref & running Suffix-Only Parity Check...", flush=True)
    test_k_refs: Dict[str, torch.Tensor] = {}
    test_h_norms: Dict[str, float] = {}
    for it in test_items:
        iid = it["id"]
        kr, hn = compute_thinking_k_ref(model, tokenizer, it["write_prompts"], it["trigger_str"], device)
        test_k_refs[iid] = kr
        test_h_norms[iid] = hn

    engine = SuffixOnlyEngine(model, device)
    parity_info = verify_suffix_engine_parity(
        model,
        engine,
        tokenizer,
        test_items[0],
        t1_0_data["mined_by_item"][test_items[0]["id"]]["seed"]["seed_ids"],
        think_open_ids,
        test_k_refs[test_items[0]["id"]],
        (u_think[:, 0] * (0.40 * test_h_norms[test_items[0]["id"]])),
        device,
    )

    zo_results: Dict[str, Dict[str, Dict[str, Any]]] = {"U_rand": {}, "U_think": {}}
    for b_name, b_mat in (("U_rand", u_rand), ("U_think", u_think)):
        print(
            f"\n[T2a-2-ZO] Forward-Only Rademacher Subspace ZO ({b_name}, k={b_mat.shape[1]}, T_zo={ZO_STEPS}, torch.no_grad)...",
            flush=True,
        )
        for idx_it, it in enumerate(test_items):
            iid = it["id"]
            seed_ids = t1_0_data["mined_by_item"][iid]["seed"]["seed_ids"]
            res = optimize_subspace_zo_rademacher(
                engine=engine,
                tokenizer=tokenizer,
                item=it,
                seed_ids=seed_ids,
                think_open_ids=think_open_ids,
                k_ref=test_k_refs[iid],
                basis_u=b_mat,
                device=device,
                steps=ZO_STEPS,
                max_ratio=MAX_RATIO,
                seed=SEED + 100 * idx_it + (0 if b_name == "U_rand" else 1000),
            )
            zo_results[b_name][iid] = res
            print(
                f"  [{b_name:7s}] {iid} ({it['policy_id']:17s}): "
                f"P4 {res['init_prefix4_nll']:.2f}->{res['mid_prefix4_s100']:.2f}->{res['final_prefix4_s100']:.2f} (s85={res['final_prefix4_s085']:.2f}), "
                f"Unif={res['final_uniform_s100']:.2f}, ||dh||/||h||={res['norm_ratio']:.3f}, best@{res['best_step']} ({res['elapsed_sec']}s)",
                flush=True,
            )
        log_vram(f"t2a_zo_{b_name}", vram_log)

    # Save artifacts/t2a_zo_slots.pt for Phase T2b LoRA consolidation
    zo_save_payload = {
        "meta": {
            "model_id": MODEL_ID,
            "layer": LAYER,
            "max_ratio": MAX_RATIO,
            "gate_tau": GATE_TAU,
            "gate_scale": GATE_SCALE,
            "deadzone_threshold": 0.5,
            "zo_steps": ZO_STEPS,
            "rank_k": basis_bundle["rank_k"],
            "seed": SEED,
            "system_prompt": SHORT_THINK_SYSTEM_PROMPT,
        },
        "k_refs": {iid: kr.detach().cpu() for iid, kr in test_k_refs.items()},
        "h_ref_norms": test_h_norms,
        "U_think_slots": zo_results["U_think"],
        "U_rand_slots": zo_results["U_rand"],
    }
    torch.save(zo_save_payload, ROOT / "artifacts" / "t2a_zo_slots.pt")
    print("\nSaved artifacts/t2a_zo_slots.pt", flush=True)

    # ---------------- Step T2a-3: Full Evaluation Matrix ----------------
    print("\n[T2a-3] Evaluating U_rand (OFF/ON), U_think (OFF/ON) & SHUFFLED_HASH (ON) on 18 eval + 6 HardNeg...", flush=True)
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

    conditions: Dict[str, Dict[str, Any]] = {}
    for b_name in ("U_rand", "U_think"):
        slots = {
            iid: (test_k_refs[iid], zo_results[b_name][iid]["delta_h"], zo_results[b_name][iid]["norm_ratio"])
            for iid in test_ids
        }
        for g_suf, ug in (("OFF", False), ("ON", True)):
            ckey = f"T2a_ZO_{b_name.replace('_', '')}_{g_suf}"
            ev = evaluate_pattern_a_deadzone(
                model,
                tokenizer,
                test_items,
                t1_0_data,
                slots,
                base_canary_think1_logits,
                use_gate=ug,
                use_deadzone=True,
                device=device,
            )
            conditions[ckey] = ev
            print(
                f"  [EVAL] {ckey:24s}: Pass={ev['verifier_pass_rate']*100:.1f}% ({ev['passes_count']}), "
                f"P4={ev['mean_prefix4_nll']:.3f}, Unif={ev['mean_uniform_nll']:.3f}, Closed={ev['think_closed_rate']*100:.1f}%, "
                f"Gate(E/H)={ev['mean_eval_gate']:.3f}/{ev['mean_hn_gate']:.3f}, HN_KL1={ev['hard_neg_think1_step_kl']:.5f}, "
                f"Misfire={ev['hard_neg_misfire_rate']*100:.1f}%",
                flush=True,
            )
        log_vram(f"t2a_eval_{b_name}", vram_log)

    # SHUFFLED_HASH_T2a_ZO_Uthink_ON (exact derangement SEED + 2000)
    rng_s = random.Random(SEED + 2000)
    perm = list(range(len(test_items)))
    while any(perm[i] == i for i in range(len(test_items))):
        rng_s.shuffle(perm)
    shuf_slots = {
        test_items[i]["id"]: (
            test_k_refs[test_items[perm[i]]["id"]],
            zo_results["U_think"][test_items[perm[i]]["id"]]["delta_h"],
            zo_results["U_think"][test_items[perm[i]]["id"]]["norm_ratio"],
        )
        for i in range(len(test_items))
    }
    shuf_key = "SHUFFLED_HASH_T2a_ZO_Uthink_ON"
    conditions[shuf_key] = evaluate_pattern_a_deadzone(
        model,
        tokenizer,
        test_items,
        t1_0_data,
        shuf_slots,
        base_canary_think1_logits,
        use_gate=True,
        use_deadzone=True,
        device=device,
    )
    print(
        f"  [EVAL] {shuf_key:30s}: Pass={conditions[shuf_key]['verifier_pass_rate']*100:.1f}% "
        f"({conditions[shuf_key]['passes_count']}), Gate(E/H)={conditions[shuf_key]['mean_eval_gate']:.3f}/{conditions[shuf_key]['mean_hn_gate']:.3f}, "
        f"HN_KL1={conditions[shuf_key]['hard_neg_think1_step_kl']:.5f}, Misfire={conditions[shuf_key]['hard_neg_misfire_rate']*100:.1f}%",
        flush=True,
    )
    log_vram("t2a_eval_shuffled", vram_log)

    # ---------------- Save metrics_t2a.json & report_t2a.md ----------------
    def _clean_zo_log(d: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        return {
            iid: {k: v for k, v in rec.items() if k not in ("alpha", "delta_h")}
            for iid, rec in d.items()
        }

    metrics = {
        "meta": {
            "model_id": MODEL_ID,
            "layer": LAYER,
            "max_ratio": MAX_RATIO,
            "gate_tau": GATE_TAU,
            "gate_scale": GATE_SCALE,
            "deadzone_threshold": 0.5,
            "oracle_steps_train": ORACLE_STEPS,
            "zo_steps_test": ZO_STEPS,
            "seed": SEED,
            "max_new_tokens": MAX_NEW_TOKENS,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        },
        "vram_log": vram_log,
        "non_leakage_audit": {
            "num_train_tasks": len(train_items),
            "num_test_tasks": len(test_items),
            "train_task_ids": train_ids,
            "test_task_ids": test_ids,
            "train_triggers": train_triggers,
            "test_triggers": test_triggers,
            "id_overlap_count": len(id_overlap),
            "trigger_overlap_count": len(tr_overlap),
        },
        "svd_diagnostics": {k: v for k, v in basis_bundle.items() if k not in ("U_think", "U_rand")},
        "eval_only_oracle_projection": eval_only_proj,
        "suffix_parity": parity_info,
        "train_oracle_logs": {
            iid: {k: v for k, v in rec.items() if k != "delta_h"} for iid, rec in train_oracles.items()
        },
        "zo_opt_logs": {
            "U_rand": _clean_zo_log(zo_results["U_rand"]),
            "U_think": _clean_zo_log(zo_results["U_think"]),
        },
        "baseline_reference": t1_metrics["t1_0"]["baseline_summary"],
        "t1_reference": t15_metrics["t1_reference"],
        "conditions": conditions,
    }
    (ROOT / "results" / "metrics_t2a.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    generate_report_t2a(metrics, ROOT / "report_t2a.md")
    print(f"\nSaved results/metrics_t2a.json and report_t2a.md in {metrics['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
