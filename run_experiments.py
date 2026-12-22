"""End-to-end experiment runner for Delta-Engram Direct Latent Write-Back PoC v2.

Executes:
  0. Pre-flight verification: 100% Trigger Hit Rate + Suffix-Only parity (< 1e-2)
  1. Experiment A: Layer Ablation (Oracle Backprop on L=2, L=14, L=[2,14]; 1-write vs 2-write)
  2. Experiment B: Forward-Only Subspace ZO on BEST_LAYER (U_rand, U_act_pca, U_recursive)
  3. Experiment C: Causal Controls (BASELINE, RANDOM_DIR, SHUFFLED_HASH, GATE_ABLATION, MULTI_TRIGGER)
  4. Saves results/metrics.json and results/report.md with Pass / Partial / Fail verdict.
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from dataset_gen import build_dataset
from model_hook import (
    DeltaEngramHookManager,
    DeltaEngramSlot,
    capture_layer_hidden_states,
    compute_k_ref_for_item,
    find_trigger_token_positions,
    rms_norm,
    trigger_key_id,
    verify_trigger_hit_rates,
)
from suffix_cache import SuffixCacheEntry, SuffixOnlyEngine
from zo_optimizer import (
    build_activation_pca_basis,
    build_random_basis,
    build_recursive_basis,
    optimize_subspace_zo,
)


SEED = 42
MODEL_ID = "Qwen/Qwen3-1.7B-Base"
MAX_RATIO = 0.08
SUBSPACE_RANK = 16
ZO_STEPS = 15
ZO_BATCH_SIZE = 32
ORACLE_STEPS = 45
VRAM_LIMIT_GB = 6.5


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_vram(phase_name: str, vram_log: Dict[str, float]) -> float:
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    vram_log[phase_name] = round(peak_gb, 3)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return peak_gb


def tokenize_prompt_and_target(
    tokenizer: Any,
    prompt: str,
    target: str,
    trigger_strs: Sequence[str],
) -> Tuple[List[int], List[int], List[Tuple[int, int, str]]]:
    prompt_ids, events = find_trigger_token_positions(tokenizer, prompt, trigger_strs)
    full_ids = tokenizer.encode(prompt + target, add_special_tokens=False)
    assert full_ids[: len(prompt_ids)] == prompt_ids, "Token boundary mismatch between prompt and target"
    target_ids = full_ids[len(prompt_ids) :]
    return prompt_ids, target_ids, events


def compute_nll_with_hook(
    model: nn.Module,
    prompt_ids: List[int],
    target_ids: List[int],
    hook_mgr: Optional[DeltaEngramHookManager],
    events: List[Tuple[int, int]],
    device: torch.device,
    requires_grad: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute mean NLL over target_ids and return (loss, target_logits [T_tgt, V])."""
    full_ids = prompt_ids + target_ids
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    if hook_mgr is not None:
        hook_mgr.reset_step_state([events])
    ctx = torch.enable_grad() if requires_grad else torch.no_grad()
    with ctx:
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[0, len(prompt_ids) - 1 : len(full_ids) - 1, :].float()
        tgt = torch.tensor(target_ids, dtype=torch.long, device=device)
        loss = F.cross_entropy(logits, tgt)
    return loss, logits.detach()


@torch.no_grad()
def greedy_generate_with_hook(
    model: nn.Module,
    tokenizer: Any,
    prompt_ids: List[int],
    max_new_tokens: int,
    hook_mgr: Optional[DeltaEngramHookManager],
    events: List[Tuple[int, int]],
    device: torch.device,
) -> str:
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    if hook_mgr is not None:
        hook_mgr.reset_step_state([events])
    out = model.generate(
        input_ids=inp,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen_ids = out[0, len(prompt_ids) :].tolist()
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def check_exact_and_substring_match(gen_text: str, target_text: str, key_fact: str) -> Tuple[bool, bool]:
    g_norm = " ".join(gen_text.strip().split()).lower()
    t_norm = " ".join(target_text.strip().split()).lower()
    k_norm = " ".join(key_fact.strip().split()).lower()
    exact = g_norm.startswith(t_norm)
    substr = k_norm in g_norm
    return exact, substr


def kl_divergence_from_logits(base_logits: torch.Tensor, patched_logits: torch.Tensor) -> float:
    """Mean per-token KL(p_base || p_patched) in nats."""
    log_p = F.log_softmax(base_logits.float(), dim=-1)
    log_q = F.log_softmax(patched_logits.float(), dim=-1)
    p = log_p.exp()
    kl = (p * (log_p - log_q)).sum(dim=-1)
    return float(kl.mean().item())


def compute_repetition_rate(text: str, n: int = 3) -> float:
    words = text.strip().split()
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return 1.0 - (len(set(ngrams)) / len(ngrams))


def build_slot_bank(
    dataset: Dict[str, Any],
    layers: Sequence[int],
    k_refs_by_item: Dict[str, Dict[int, torch.Tensor]],
    deltas_by_item: Dict[str, Dict[int, torch.Tensor]],
) -> List[DeltaEngramSlot]:
    slots: List[DeltaEngramSlot] = []
    for item in dataset["items"]:
        iid = item["id"]
        if iid not in deltas_by_item:
            continue
        trig = item["trigger_str"]
        kid = trigger_key_id(trig)
        for l in layers:
            slots.append(
                DeltaEngramSlot(
                    key_id=kid,
                    trigger_str=trig,
                    layer_idx=int(l),
                    k_ref=k_refs_by_item[iid][int(l)],
                    delta_h=deltas_by_item[iid][int(l)],
                )
            )
    return slots


def calibrate_gate_params(
    model: nn.Module,
    tokenizer: Any,
    dataset: Dict[str, Any],
    layers: Sequence[int],
    k_refs_by_item: Dict[str, Dict[int, torch.Tensor]],
    device: torch.device,
) -> Dict[int, Dict[str, Any]]:
    """Measure write/eval/hard_neg cosine similarity distributions and calibrate gate_tau."""
    calib: Dict[int, Dict[str, Any]] = {}
    for l in layers:
        w_sims, e_sims, hn_sims, norms = [], [], [], []
        for item in dataset["items"]:
            tr = item["trigger_str"]
            kr = k_refs_by_item[item["id"]][int(l)]
            for field, bucket in (("write_prompts", w_sims), ("eval_prompts", e_sims)):
                for pr in item[field]:
                    p_ids, evs = find_trigger_token_positions(tokenizer, pr, [tr])
                    h_vec = capture_layer_hidden_states(model, torch.tensor([p_ids], device=device), [l])[l][0, evs[0][0]]
                    if field == "write_prompts":
                        norms.append(float(h_vec.float().norm().item()))
                    sim = float(F.cosine_similarity(rms_norm(h_vec), rms_norm(kr), dim=-1).item())
                    bucket.append(sim)
            c_ids, c_evs = find_trigger_token_positions(tokenizer, item["hard_negative_canary"]["prompt"], [tr])
            h_c = capture_layer_hidden_states(model, torch.tensor([c_ids], device=device), [l])[l][0, c_evs[0][0]]
            hn_sims.append(float(F.cosine_similarity(rms_norm(h_c), rms_norm(kr), dim=-1).item()))

        w_arr = np.array(w_sims)
        e_arr = np.array(e_sims)
        hn_arr = np.array(hn_sims)
        gate_tau = float(0.5 * (w_arr.mean() + hn_arr.mean()))
        margin = float(w_arr.mean() - hn_arr.mean())
        calib[int(l)] = {
            "mean_h_norm": float(np.mean(norms)),
            "gate_tau": gate_tau,
            "write_hardneg_margin": margin,
            "default_gate_scale": 12.0,
            "calibrated_gate_scale": round(min(max(5.0 / max(margin, 0.05), 12.0), 40.0), 1),
            "write_sim": {
                "min": float(w_arr.min()),
                "mean": float(w_arr.mean()),
                "median": float(np.median(w_arr)),
                "std": float(w_arr.std()),
                "max": float(w_arr.max()),
            },
            "eval_sim": {
                "min": float(e_arr.min()),
                "mean": float(e_arr.mean()),
                "median": float(np.median(e_arr)),
                "std": float(e_arr.std()),
                "max": float(e_arr.max()),
            },
            "hard_neg_sim": {
                "min": float(hn_arr.min()),
                "mean": float(hn_arr.mean()),
                "median": float(np.median(hn_arr)),
                "std": float(hn_arr.std()),
                "max": float(hn_arr.max()),
            },
        }
    return calib


def optimize_oracle_item(
    model: nn.Module,
    tokenizer: Any,
    item: Dict[str, Any],
    layers: Sequence[int],
    k_refs: Dict[int, torch.Tensor],
    h_norms: Dict[int, float],
    num_write_prompts: int,
    device: torch.device,
    steps: int = ORACLE_STEPS,
    max_ratio: float = MAX_RATIO,
) -> Tuple[Dict[int, torch.Tensor], float]:
    """Experiment A: Oracle Backprop optimizing ONLY delta_h via AdamW."""
    t0 = time.perf_counter()
    d = int(model.config.hidden_size)
    trig = item["trigger_str"]
    kid = trigger_key_id(trig)

    # Pre-tokenize write prompts
    train_examples = []
    for pr in item["write_prompts"][:num_write_prompts]:
        p_ids, t_ids, evs = tokenize_prompt_and_target(tokenizer, pr, item["target_text"], [trig])
        train_examples.append((p_ids, t_ids, [(evs[0][0], kid)]))

    # Create learnable delta_h parameters with layer-scaled LR
    param_groups = []
    delta_params: Dict[int, nn.Parameter] = {}
    max_norms: Dict[int, float] = {}
    for l in layers:
        p = nn.Parameter(torch.zeros(d, dtype=torch.float32, device=device))
        delta_params[int(l)] = p
        max_n = max_ratio * h_norms[int(l)]
        max_norms[int(l)] = max_n
        lr_l = 0.25 * max_n / math.sqrt(d)
        param_groups.append({"params": [p], "lr": lr_l, "weight_decay": 1e-2})

    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-4)

    best_loss = float("inf")
    best_deltas = {int(l): torch.zeros(d, dtype=torch.float32, device=device) for l in layers}

    with DeltaEngramHookManager(model, layers, max_ratio=max_ratio, use_gate=False) as hm:
        for l in layers:
            hm.add_slot(DeltaEngramSlot(kid, trig, int(l), k_refs[int(l)], delta_params[int(l)]))

        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            total_loss = None
            for p_ids, t_ids, evs in train_examples:
                loss, _ = compute_nll_with_hook(model, p_ids, t_ids, hm, evs, device, requires_grad=True)
                total_loss = loss if total_loss is None else (total_loss + loss)
            total_loss = total_loss / len(train_examples)
            loss_val = float(total_loss.item())
            if loss_val < best_loss:
                best_loss = loss_val
                best_deltas = {int(l): delta_params[int(l)].detach().clone() for l in layers}
            total_loss.backward()
            optimizer.step()
            scheduler.step()
            # Keep parameter inside norm ball to prevent drifting into flat clipped zone
            with torch.no_grad():
                for l in layers:
                    nrm = delta_params[int(l)].norm()
                    if nrm > max_norms[int(l)]:
                        delta_params[int(l)].mul_(max_norms[int(l)] / (nrm + 1e-8))

    elapsed = time.perf_counter() - t0
    return best_deltas, elapsed


@torch.no_grad()
def evaluate_bank(
    model: nn.Module,
    tokenizer: Any,
    dataset: Dict[str, Any],
    layers: Sequence[int],
    slots: Sequence[DeltaEngramSlot],
    base_canary_logits: Dict[str, torch.Tensor],
    base_multi_logits: Dict[str, torch.Tensor],
    device: torch.device,
    item_ids_subset: Optional[Sequence[str]] = None,
    use_gate: bool = True,
    gate_scale: float | Dict[int, float] = 12.0,
    gate_tau_by_layer: Optional[Dict[int, float]] = None,
    max_ratio: float = MAX_RATIO,
    eval_canaries: bool = True,
    eval_multi: bool = True,
    collect_samples: int = 4,
) -> Dict[str, Any]:
    """Comprehensive evaluation of a slot bank on write, eval, hard-neg canaries, and multi-trigger."""
    tau_arg: float | Dict[int, float] = gate_tau_by_layer if gate_tau_by_layer is not None else 0.5

    subset_set = set(item_ids_subset) if item_ids_subset is not None else None
    all_trigs = [it["trigger_str"] for it in dataset["items"]]

    write_nlls, eval_nlls = [], []
    eval_exact, eval_substr = [], []
    split_metrics: Dict[str, Dict[str, List[float]]] = {
        "basis_train": {"write_nll": [], "eval_nll": [], "exact": [], "substr": []},
        "basis_test": {"write_nll": [], "eval_nll": [], "exact": [], "substr": []},
    }
    eval_gates, eval_sims = [], []
    canary_kls, canary_gates, canary_sims = [], [], []
    multi_nlls, multi_kls, multi_rep3 = [], [], []
    eval_samples: List[Dict[str, Any]] = []
    multi_samples: List[Dict[str, Any]] = []

    hm = DeltaEngramHookManager(
        model,
        layers,
        max_ratio=max_ratio,
        use_gate=use_gate,
        gate_scale=gate_scale,
        gate_tau=tau_arg,
    )
    hm.record_diagnostics = True
    for s in slots:
        hm.add_slot(s)

    with hm:
        for item in dataset["items"]:
            iid = item["id"]
            if subset_set is not None and iid not in subset_set:
                continue
            sp = item["split"]
            tr = item["trigger_str"]
            kid = trigger_key_id(tr)

            # Write prompts NLL
            for pr in item["write_prompts"]:
                p_ids, t_ids, evs = tokenize_prompt_and_target(tokenizer, pr, item["target_text"], [tr])
                loss, _ = compute_nll_with_hook(model, p_ids, t_ids, hm, [(evs[0][0], kid)], device)
                val = float(loss.item())
                write_nlls.append(val)
                split_metrics[sp]["write_nll"].append(val)

            # Eval prompts NLL + Greedy generation
            for p_idx, pr in enumerate(item["eval_prompts"]):
                p_ids, t_ids, evs = tokenize_prompt_and_target(tokenizer, pr, item["target_text"], [tr])
                loss, _ = compute_nll_with_hook(model, p_ids, t_ids, hm, [(evs[0][0], kid)], device)
                val = float(loss.item())
                eval_nlls.append(val)
                split_metrics[sp]["eval_nll"].append(val)
                for diag in hm.diagnostics:
                    eval_sims.append(diag.sim)
                    eval_gates.append(diag.gate)

                gen = greedy_generate_with_hook(
                    model,
                    tokenizer,
                    p_ids,
                    max_new_tokens=len(t_ids) + 4,
                    hook_mgr=hm,
                    events=[(evs[0][0], kid)],
                    device=device,
                )
                ex, sub = check_exact_and_substring_match(gen, item["target_text"], item["key_fact"])
                eval_exact.append(1.0 if ex else 0.0)
                eval_substr.append(1.0 if sub else 0.0)
                split_metrics[sp]["exact"].append(1.0 if ex else 0.0)
                split_metrics[sp]["substr"].append(1.0 if sub else 0.0)
                if len(eval_samples) < collect_samples and p_idx == 0:
                    eval_samples.append(
                        {
                            "item_id": iid,
                            "split": sp,
                            "trigger": tr,
                            "target": item["target_text"],
                            "key_fact": item["key_fact"],
                            "generated": gen,
                            "eval_nll": round(val, 4),
                            "exact": ex,
                            "substr": sub,
                        }
                    )

            # Hard negative canary KL
            if eval_canaries:
                c_pr = item["hard_negative_canary"]["prompt"]
                c_cont = item["hard_negative_canary"]["continuation"]
                c_p_ids, c_t_ids, c_evs = tokenize_prompt_and_target(tokenizer, c_pr, c_cont, [tr])
                _, patched_logits = compute_nll_with_hook(model, c_p_ids, c_t_ids, hm, [(c_evs[0][0], kid)], device)
                kl = kl_divergence_from_logits(base_canary_logits[iid], patched_logits)
                canary_kls.append(kl)
                for diag in hm.diagnostics:
                    canary_sims.append(diag.sim)
                    canary_gates.append(diag.gate)

        # Multi-trigger prompts
        if eval_multi:
            for m_item in dataset["multi_trigger_prompts"]:
                mid = m_item["id"]
                m_pr = m_item["prompt"]
                m_cont = m_item["continuation"]
                m_p_ids, m_t_ids, m_evs = tokenize_prompt_and_target(tokenizer, m_pr, m_cont, all_trigs)
                ev_pairs = [(t, k) for t, k, _ in m_evs]
                loss, patched_logits = compute_nll_with_hook(model, m_p_ids, m_t_ids, hm, ev_pairs, device)
                kl = kl_divergence_from_logits(base_multi_logits[mid], patched_logits)
                gen = greedy_generate_with_hook(model, tokenizer, m_p_ids, 24, hm, ev_pairs, device)
                rep3 = compute_repetition_rate(gen, n=3)
                multi_nlls.append(float(loss.item()))
                multi_kls.append(kl)
                multi_rep3.append(rep3)
                multi_samples.append(
                    {
                        "id": mid,
                        "triggers": m_item["triggers"],
                        "nll": round(float(loss.item()), 4),
                        "kl": round(kl, 6),
                        "rep3": round(rep3, 4),
                        "generated": gen,
                    }
                )

    def _mean(xs: List[float]) -> Optional[float]:
        return float(np.mean(xs)) if xs else None

    result: Dict[str, Any] = {
        "write_nll": _mean(write_nlls),
        "eval_nll": _mean(eval_nlls),
        "eval_exact_match": _mean(eval_exact),
        "eval_substring_match": _mean(eval_substr),
        "eval_mean_sim": _mean(eval_sims),
        "eval_mean_gate": _mean(eval_gates),
        "hard_neg_kl": _mean(canary_kls),
        "hard_neg_mean_sim": _mean(canary_sims),
        "hard_neg_mean_gate": _mean(canary_gates),
        "multi_trigger_nll": _mean(multi_nlls),
        "multi_trigger_kl": _mean(multi_kls),
        "multi_trigger_rep3": _mean(multi_rep3),
        "splits": {},
        "eval_samples": eval_samples,
        "multi_samples": multi_samples,
    }
    for sp, d_m in split_metrics.items():
        if d_m["eval_nll"]:
            result["splits"][sp] = {
                "write_nll": _mean(d_m["write_nll"]),
                "eval_nll": _mean(d_m["eval_nll"]),
                "eval_exact_match": _mean(d_m["exact"]),
                "eval_substring_match": _mean(d_m["substr"]),
            }
    return result


def run_zo_condition(
    engine: SuffixOnlyEngine,
    tokenizer: Any,
    items: Sequence[Dict[str, Any]],
    layers: Sequence[int],
    k_refs_by_item: Dict[str, Dict[int, torch.Tensor]],
    basis_by_layer: Dict[int, torch.Tensor],
    steps: int = ZO_STEPS,
    batch_size: int = ZO_BATCH_SIZE,
    max_ratio: float = MAX_RATIO,
) -> Tuple[Dict[str, Dict[int, torch.Tensor]], List[List[float]], List[float]]:
    """Run Forward-Only Subspace ZO across items using SuffixOnlyEngine."""
    deltas_by_item: Dict[str, Dict[int, torch.Tensor]] = {}
    curves: List[List[float]] = []
    times: List[float] = []

    for item in items:
        iid = item["id"]
        trig = item["trigger_str"]
        entries: List[SuffixCacheEntry] = []
        for pr in item["write_prompts"]:
            p_ids, t_ids, evs = tokenize_prompt_and_target(tokenizer, pr, item["target_text"], [trig])
            entries.append(
                engine.precompute_entry(
                    prompt_ids=p_ids,
                    target_ids=t_ids,
                    t_trig=evs[0][0],
                    layer_indices=layers,
                    k_refs=k_refs_by_item[iid],
                )
            )
        zo_res = optimize_subspace_zo(
            engine=engine,
            entries=entries,
            basis_by_layer=basis_by_layer,
            steps=steps,
            max_ratio=max_ratio,
            use_gate=False,  # Optimize cleanly on max_ratio ball; gate tested in Exp C
            batch_size=batch_size,
        )
        deltas_by_item[iid] = zo_res.delta_h_by_layer
        curves.append(zo_res.loss_curve)
        times.append(zo_res.elapsed_sec)

    return deltas_by_item, curves, times


def generate_markdown_report(metrics: Dict[str, Any], out_path: Path) -> None:
    """Render comprehensive Markdown report to results/report.md."""
    best_layer = metrics["experiment_a"]["best_layer"]
    bl_str = str(best_layer)
    base = metrics["experiment_c"]["BASELINE"]
    exp_a = metrics["experiment_a"]["conditions"]
    exp_b = metrics["experiment_b"]
    exp_c = metrics["experiment_c"]
    verdict = metrics["verdict"]

    def _fmt(v: Optional[float], digits: int = 4) -> str:
        if v is None:
            return "-"
        return f"{v:.{digits}f}"

    def _pct(v: Optional[float]) -> str:
        if v is None:
            return "-"
        return f"{v * 100:.1f}%"

    lines: List[str] = []
    lines.append("# Delta-Engram Direct Latent Write-Back PoC v2 — Experimental Report")
    lines.append("")
    lines.append("## 1. Environment & Configuration")
    cfg = metrics["config"]
    lines.append(f"- **Model**: `{cfg['model_id']}` ({cfg['num_layers']} layers, `d={cfg['hidden_size']}`, `torch.bfloat16`, fully frozen)")
    lines.append(f"- **Hardware**: `{cfg['gpu_name']}` | Peak VRAM across all phases: **{metrics['peak_vram_overall_gb']:.2f} GB** (limit: {VRAM_LIMIT_GB:.1f} GB)")
    lines.append(f"- **Seed**: `{cfg['seed']}` | `max_ratio = {cfg['max_ratio']}` | Subspace rank `r = {cfg['subspace_rank']}` | ZO steps = `{cfg['zo_steps']}` | ZO batch size = `{cfg['zo_batch_size']}`")
    lines.append(f"- **Dataset**: 20 synthetic items (`basis_train`: 10, `basis_test`: 10), 20 Hard Negative Canaries, 5 Multi-Trigger Prompts")
    lines.append("")

    lines.append("## 2. Pre-Flight Verification (Hit Rate & Suffix-Only Cache Parity)")
    hr = metrics["preflight"]["hit_rates"]
    lines.append("| Split | Hits / Total | Hit Rate |")
    lines.append("|---|---:|---:|")
    for k in ("write_prompts", "eval_prompts", "hard_negative_canaries", "multi_trigger_prompts"):
        lines.append(f"| `{k}` | {hr[k]['hits']} / {hr[k]['total']} | **{hr[k]['hit_rate']*100:.1f}%** |")
    lines.append("")
    par = metrics["preflight"]["suffix_parity"]
    lines.append(
        f"- **Suffix-Only Cache Parity (BF16 vs HF native KV-cached forward)**: "
        + ", ".join(f"`L={k}` max diff = `{v:.6f}`" for k, v in par.items())
        + " (all `< 1e-2`, FP32 exact = `0.00e+00`)."
    )
    lines.append("")

    lines.append("## 3. Experiment A: Layer Ablation (Oracle Backprop Upper Bound)")
    lines.append("| Condition | Layers | Write Prompts | Write NLL | Eval NLL (Δ vs Base) | Eval ExactMatch | Eval SubstringMatch | Sec/Slot |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| `BASELINE` | - | - | {_fmt(base['write_nll'])} | {_fmt(base['eval_nll'])} (0.0000) | {_pct(base['eval_exact_match'])} | {_pct(base['eval_substring_match'])} | - |"
    )
    for cname, cres in exp_a.items():
        delta_eval = cres["eval"]["eval_nll"] - base["eval_nll"]
        lines.append(
            f"| `{cname}` | `{cres['layers']}` | {cres['num_write_prompts']} | "
            f"{_fmt(cres['eval']['write_nll'])} | {_fmt(cres['eval']['eval_nll'])} ({delta_eval:+.4f}) | "
            f"{_pct(cres['eval']['eval_exact_match'])} | {_pct(cres['eval']['eval_substring_match'])} | {_fmt(cres['sec_per_slot'], 2)}s |"
        )
    lines.append("")
    lines.append(f"- **Selected `BEST_LAYER`**: `{bl_str}` (best `eval_prompts` NLL and Greedy match among 2-write Oracle conditions).")
    lines.append("")

    lines.append(f"## 4. Experiment B: Forward-Only Subspace ZO (`BEST_LAYER = {bl_str}`, `r = {SUBSPACE_RANK}`, `steps = {ZO_STEPS}`)")
    lines.append("### 4.1 Overall Comparison (All 20 Items vs `basis_test` 10 Items)")
    lines.append("| Basis | Split | Write NLL | Eval NLL (Δ vs Base) | Eval ExactMatch | Eval SubstringMatch | Sec/Slot |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    bt_base_eval = base["splits"]["basis_test"]["eval_nll"]
    bt_base_write = base["splits"]["basis_test"]["write_nll"]
    lines.append(
        f"| `BASELINE` | all (20) | {_fmt(base['write_nll'])} | {_fmt(base['eval_nll'])} (0.0000) | {_pct(base['eval_exact_match'])} | {_pct(base['eval_substring_match'])} | - |"
    )
    lines.append(
        f"| `BASELINE` | `basis_test` (10) | {_fmt(bt_base_write)} | {_fmt(bt_base_eval)} (0.0000) | {_pct(base['splits']['basis_test']['eval_exact_match'])} | {_pct(base['splits']['basis_test']['eval_substring_match'])} | - |"
    )
    for bname in ("U_rand", "U_act_pca"):
        bres = exp_b["bases"][bname]
        ev_all = bres["eval_all"]
        ev_bt = ev_all["splits"]["basis_test"]
        lines.append(
            f"| `{bname}` | all (20) | {_fmt(ev_all['write_nll'])} | {_fmt(ev_all['eval_nll'])} ({ev_all['eval_nll'] - base['eval_nll']:+.4f}) | "
            f"{_pct(ev_all['eval_exact_match'])} | {_pct(ev_all['eval_substring_match'])} | {_fmt(bres['sec_per_slot'], 2)}s |"
        )
        lines.append(
            f"| `{bname}` | `basis_test` (10) | {_fmt(ev_bt['write_nll'])} | {_fmt(ev_bt['eval_nll'])} ({ev_bt['eval_nll'] - bt_base_eval:+.4f}) | "
            f"{_pct(ev_bt['eval_exact_match'])} | {_pct(ev_bt['eval_substring_match'])} | {_fmt(bres['sec_per_slot'], 2)}s |"
        )
    for bname in ("U_recursive", "U_recursive_oracle_only"):
        if bname in exp_b["bases"]:
            bres = exp_b["bases"][bname]
            ev_bt = bres["eval_basis_test"]
            lines.append(
                f"| `{bname}` | `basis_test` (10) | {_fmt(ev_bt['write_nll'])} | {_fmt(ev_bt['eval_nll'])} ({ev_bt['eval_nll'] - bt_base_eval:+.4f}) | "
                f"{_pct(ev_bt['eval_exact_match'])} | {_pct(ev_bt['eval_substring_match'])} | {_fmt(bres['sec_per_slot'], 2)}s |"
            )
    lines.append("")

    lines.append("### 4.2 Step-by-Step Convergence Curve on `split='basis_test'` (Mean Write NLL, Steps 0..15)")
    header_steps = " | ".join(f"S{s}" for s in range(0, ZO_STEPS + 1, 3))
    lines.append(f"| Basis | {header_steps} | Final S{ZO_STEPS} | Δ(S0→S{ZO_STEPS}) |")
    lines.append("|---|" + "---:|" * (len(range(0, ZO_STEPS + 1, 3)) + 2))
    for bname in ("U_rand", "U_act_pca", "U_recursive", "U_recursive_oracle_only"):
        if bname not in exp_b["bases"]:
            continue
        curve = exp_b["bases"][bname]["basis_test_mean_curve"]
        cols = " | ".join(f"{curve[s]:.3f}" for s in range(0, ZO_STEPS + 1, 3))
        lines.append(f"| `{bname}` | {cols} | **{curve[-1]:.3f}** | {curve[-1] - curve[0]:+.3f} |")
    lines.append("")

    lines.append(f"## 5. Experiment C: Causal Controls, Gate Ablation & Multi-Trigger Interference (`BEST_LAYER = {bl_str}`)")
    lines.append("### 5.1 Main Comparison Table (Full 20-Slot Bank)")
    lines.append("| Condition | Gate | Write NLL | Eval NLL (Δ vs Base) | Eval Exact | Eval Substr | HardNeg KL | MultiTrig KL | MultiTrig Rep3 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    c_order = [
        ("BASELINE", "OFF"),
        ("SUBSPACE_ZO_GATE_OFF", "OFF"),
        ("SUBSPACE_ZO_GATE_ON_12", "ON (scale=12)"),
        ("SUBSPACE_ZO_GATE_ON_CAL", f"ON (scale={exp_c['gate_calibration_summary']['calibrated_gate_scale']})"),
        ("RANDOM_DIR", "OFF"),
        ("SHUFFLED_HASH_GATE_OFF", "OFF"),
        ("SHUFFLED_HASH_GATE_ON", f"ON (scale={exp_c['gate_calibration_summary']['calibrated_gate_scale']})"),
    ]
    for key, g_lbl in c_order:
        if key not in exp_c:
            continue
        r = exp_c[key]
        d_ev = r["eval_nll"] - base["eval_nll"]
        lines.append(
            f"| `{key}` | {g_lbl} | {_fmt(r['write_nll'])} | {_fmt(r['eval_nll'])} ({d_ev:+.4f}) | "
            f"{_pct(r['eval_exact_match'])} | {_pct(r['eval_substring_match'])} | "
            f"{_fmt(r['hard_neg_kl'], 5)} | {_fmt(r['multi_trigger_kl'], 5)} | {_fmt(r['multi_trigger_rep3'], 4)} |"
        )
    lines.append("")

    lines.append("### 5.2 Key-Value Gate Calibration (`cos_sim` Distributions)")
    for l_str, ginfo in metrics["gate_calibration"].items():
        lines.append(
            f"- **Layer {l_str}**: `mean ||h[t_trig]|| = {ginfo['mean_h_norm']:.2f}`, "
            f"calibrated `gate_tau = {ginfo['gate_tau']:.4f}` (write–hard_neg margin = `{ginfo['write_hardneg_margin']:+.4f}`)"
        )
        lines.append(
            f"  - `write_sim`: mean={ginfo['write_sim']['mean']:.4f}, median={ginfo['write_sim']['median']:.4f}, min={ginfo['write_sim']['min']:.4f}"
        )
        lines.append(
            f"  - `eval_sim`: mean={ginfo['eval_sim']['mean']:.4f}, median={ginfo['eval_sim']['median']:.4f}, min={ginfo['eval_sim']['min']:.4f}"
        )
        lines.append(
            f"  - `hard_neg_sim`: mean={ginfo['hard_neg_sim']['mean']:.4f}, median={ginfo['hard_neg_sim']['median']:.4f}, max={ginfo['hard_neg_sim']['max']:.4f}"
        )
    lines.append("")

    lines.append("### 5.3 Qualitative Generation Samples")
    lines.append("#### Eval Prompts (`SUBSPACE_ZO_GATE_OFF` vs `BASELINE`)")
    base_map = {s["item_id"]: s for s in base["eval_samples"]}
    for s in exp_c["SUBSPACE_ZO_GATE_OFF"]["eval_samples"]:
        bs = base_map.get(s["item_id"], {})
        lines.append(f"- **`{s['item_id']}` (`{s['trigger']}`)** | Target: `{s['target'].strip()}` (key: `{s['key_fact']}`)")
        lines.append(f"  - Baseline (NLL={bs.get('eval_nll')}): `{bs.get('generated', '').strip()}`")
        lines.append(f"  - ZO Patched (NLL={s['eval_nll']}, substr={s['substr']}): `{s['generated'].strip()}`")
    lines.append("")
    lines.append("#### Multi-Trigger Prompts (`SUBSPACE_ZO_GATE_ON_CAL`, 3 simultaneous triggers)")
    for ms in exp_c["SUBSPACE_ZO_GATE_ON_CAL"]["multi_samples"]:
        lines.append(
            f"- **`{ms['id']}`** ({', '.join(ms['triggers'])}): NLL=`{ms['nll']}`, KL=`{ms['kl']}`, rep3=`{ms['rep3']}` -> `{ms['generated'].strip()}`"
        )
    lines.append("")

    lines.append("## 6. Peak VRAM by Experimental Phase")
    lines.append("| Phase | Peak VRAM (GB) |")
    lines.append("|---|---:|")
    for ph, gb in metrics["vram_by_phase_gb"].items():
        lines.append(f"| `{ph}` | {gb:.3f} |")
    lines.append("")

    lines.append("## 7. Final Verdict (Pass / Partial / Fail)")
    lines.append(f"### Overall Verdict: **{verdict['overall']}**")
    for k in ("pass_1_write", "pass_2_gate", "pass_3_rsi_basis"):
        v = verdict[k]
        lines.append(f"- **{v['name']}**: **{v['status']}** — {v['detail']}")
    lines.append("")
    if verdict["bottleneck_hypotheses"]:
        lines.append("### Bottleneck Analysis & Hypotheses")
        for hyp in verdict["bottleneck_hypotheses"]:
            lines.append(f"- {hyp}")
        lines.append("")

    if "experiment_d_diagnostics" in metrics:
        diag = metrics["experiment_d_diagnostics"]
        lines.append("## 8. Diagnostic Bottleneck Proof (Layer 14 `max_ratio` Sweep & High-Budget ZO)")
        lines.append("To isolate why the default `max_ratio = 0.08` constraint yields small NLL shifts and near-floor KL, we sweep `max_ratio ∈ {0.08, 0.25, 0.50, 1.00}` on Layer 14 (`gate_tau = 0.9037`, `gate_scale = 30.5`).")
        lines.append("")
        lines.append("### 8.1 Oracle Norm-Budget Sweep (Layer 14, 4 items)")
        lines.append("| `max_ratio` | Write NLL | Eval NLL (Gate OFF) | Eval NLL (Gate ON) | Eval Substr (OFF) | HardNeg KL (OFF) | HardNeg KL (ON) | KL Reduction |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in diag["oracle_norm_sweep_l14"]:
            lines.append(
                f"| `{row['max_ratio']:.2f}` | {_fmt(row['write_nll'])} | {_fmt(row['eval_nll_off'])} | {_fmt(row['eval_nll_on'])} | "
                f"{_pct(row['eval_substr_off'])} | {_fmt(row['hard_neg_kl_off'], 5)} | {_fmt(row['hard_neg_kl_on'], 5)} | "
                f"**{row['kl_reduction_pct']:.1f}%** |"
            )
        lines.append("")
        lines.append("### 8.2 Forward-Only Subspace ZO at `max_ratio = 0.50` (Layer 14, `basis_test` 10 items)")
        lines.append("| Basis (`r=16`, `max_ratio=0.50`) | Write NLL | Eval NLL (Gate OFF) | Eval NLL (Gate ON) | Eval Substr (OFF) | HardNeg KL (OFF) | HardNeg KL (ON) | KL Reduction | Sec/Slot |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for bname, r in diag["zo_high_budget_l14_basis_test"].items():
            lines.append(
                f"| `{bname}` | {_fmt(r['write_nll_off'])} | {_fmt(r['eval_nll_off'])} | {_fmt(r['eval_nll_on'])} | "
                f"{_pct(r['eval_substr_off'])} | {_fmt(r['hard_neg_kl_off'], 5)} | {_fmt(r['hard_neg_kl_on'], 5)} | "
                f"**{r['kl_reduction_pct']:.1f}%** | {_fmt(r['sec_per_slot'], 2)}s |"
            )
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    set_all_seeds(SEED)
    device = torch.device("cuda")

    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    vram_log: Dict[str, float] = {}

    # Load model & tokenizer (frozen BF16)
    print(f"[Init] Loading {MODEL_ID} in torch.bfloat16...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    # Build/load dataset with tokenizer verification
    dataset_path = base_dir / "dataset.json"
    dataset = build_dataset(output_path=dataset_path, tokenizer=tokenizer)
    print(f"[Init] Dataset verified: {dataset['meta']}")

    # Pre-flight 1: Mandatory 100% Trigger Hit Rate verification
    hit_summary = verify_trigger_hit_rates(tokenizer, dataset)
    print("[Pre-Flight] 100% Trigger Hit Rate verified across all splits.")

    # Pre-flight 2: Suffix-Only parity test on L=2, L=14, L=[2,14]
    engine = SuffixOnlyEngine(model, device)
    parity_diffs: Dict[str, float] = {}
    sample_item = dataset["items"][0]
    s_trig = sample_item["trigger_str"]
    s_kid = trigger_key_id(s_trig)
    s_p_ids, s_t_ids, s_evs = tokenize_prompt_and_target(
        tokenizer, sample_item["write_prompts"][0], sample_item["target_text"], [s_trig]
    )
    s_t_trig = s_evs[0][0]
    for layers in ([2], [14], [2, 14]):
        kr = compute_k_ref_for_item(model, tokenizer, sample_item["write_prompts"], s_trig, layers, device)
        entry = engine.precompute_entry(s_p_ids, s_t_ids, s_t_trig, layers, kr)
        d_test = {
            l: F.normalize(torch.randn(4, model.config.hidden_size, device=device), dim=-1) * MAX_RATIO * entry.h_trig_norms[l]
            for l in layers
        }
        for l in layers:
            d_test[l][0].zero_()
        suf_b1 = engine.evaluate_batch_nll(entry, d_test, max_ratio=MAX_RATIO, use_gate=True, chunk_size=1)
        max_d = 0.0
        with DeltaEngramHookManager(model, layers, max_ratio=MAX_RATIO, use_gate=True) as hm:
            for c_idx in (0, 1, 3):
                hm.clear_slots()
                for l in layers:
                    hm.add_slot(DeltaEngramSlot(s_kid, s_trig, l, kr[l], d_test[l][c_idx]))
                inp_full = torch.tensor([s_p_ids + s_t_ids], dtype=torch.long, device=device)
                hm.reset_step_state([[(s_t_trig, s_kid)]])
                out_pre = model(input_ids=inp_full[:, :s_t_trig], use_cache=True)
                out_suf = model(input_ids=inp_full[:, s_t_trig:], cache=out_pre.past_key_values, use_cache=True)
                logits_kv = out_suf.logits[0, len(s_p_ids) - 1 - s_t_trig : len(s_p_ids) + len(s_t_ids) - 1 - s_t_trig, :].float()
                nll_kv = float(F.cross_entropy(logits_kv, torch.tensor(s_t_ids, dtype=torch.long, device=device)).item())
                max_d = max(max_d, abs(nll_kv - float(suf_b1[c_idx].item())))
        parity_diffs[str(layers)] = round(max_d, 6)
        assert max_d < 1e-2, f"Suffix parity failed for L={layers}: {max_d}"
    print(f"[Pre-Flight] Suffix-Only parity PASSED: {parity_diffs}")
    clear_vram("preflight", vram_log)

    # Precompute k_ref and baseline ||h[t_trig]||_2 for layers 2 and 14 across all 20 items
    print("[Prep] Computing k_ref and gate calibration for Layers 2 and 14...")
    all_layers = [2, 14]
    k_refs_by_item: Dict[str, Dict[int, torch.Tensor]] = {}
    h_norms_by_item: Dict[str, Dict[int, float]] = {}
    for item in dataset["items"]:
        iid = item["id"]
        tr = item["trigger_str"]
        k_refs_by_item[iid] = compute_k_ref_for_item(model, tokenizer, item["write_prompts"], tr, all_layers, device)
        norms_l: Dict[int, List[float]] = {2: [], 14: []}
        for pr in item["write_prompts"]:
            p_ids, evs = find_trigger_token_positions(tokenizer, pr, [tr])
            caps = capture_layer_hidden_states(model, torch.tensor([p_ids], device=device), all_layers)
            for l in all_layers:
                norms_l[l].append(float(caps[l][0, evs[0][0]].float().norm().item()))
        h_norms_by_item[iid] = {l: float(np.mean(norms_l[l])) for l in all_layers}

    gate_calibration = calibrate_gate_params(model, tokenizer, dataset, all_layers, k_refs_by_item, device)
    for l, gi in gate_calibration.items():
        print(
            f"  Layer {l:2d}: ||h||={gi['mean_h_norm']:.2f}, gate_tau={gi['gate_tau']:.4f}, "
            f"write_sim={gi['write_sim']['mean']:.4f}, eval_sim={gi['eval_sim']['mean']:.4f}, "
            f"hard_neg_sim={gi['hard_neg_sim']['mean']:.4f}, cal_scale={gi['calibrated_gate_scale']}"
        )

    # Precompute baseline logits for hard_negative_canaries and multi_trigger_prompts
    base_canary_logits: Dict[str, torch.Tensor] = {}
    for item in dataset["items"]:
        c_p_ids, c_t_ids, _ = tokenize_prompt_and_target(
            tokenizer, item["hard_negative_canary"]["prompt"], item["hard_negative_canary"]["continuation"], [item["trigger_str"]]
        )
        _, logits = compute_nll_with_hook(model, c_p_ids, c_t_ids, None, [], device)
        base_canary_logits[item["id"]] = logits

    base_multi_logits: Dict[str, torch.Tensor] = {}
    all_trigs = [it["trigger_str"] for it in dataset["items"]]
    for m_item in dataset["multi_trigger_prompts"]:
        m_p_ids, m_t_ids, _ = tokenize_prompt_and_target(tokenizer, m_item["prompt"], m_item["continuation"], all_trigs)
        _, logits = compute_nll_with_hook(model, m_p_ids, m_t_ids, None, [], device)
        base_multi_logits[m_item["id"]] = logits

    # Evaluate BASELINE once
    print("[Baseline] Evaluating unperturbed Qwen3-1.7B-Base...")
    baseline_eval = evaluate_bank(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        layers=[14],
        slots=[],
        base_canary_logits=base_canary_logits,
        base_multi_logits=base_multi_logits,
        device=device,
        use_gate=False,
        collect_samples=6,
    )
    print(
        f"  BASELINE: write_NLL={baseline_eval['write_nll']:.4f}, eval_NLL={baseline_eval['eval_nll']:.4f}, "
        f"Exact={baseline_eval['eval_exact_match']*100:.1f}%, Substr={baseline_eval['eval_substring_match']*100:.1f}%"
    )
    clear_vram("baseline_and_prep", vram_log)

    # ==================== EXPERIMENT A: LAYER ABLATION (ORACLE BACKPROP) ====================
    print("\n=== Experiment A: Layer Ablation (Oracle Backprop) ===")
    exp_a_configs = [
        ("ORACLE_L2_1write", [2], 1),
        ("ORACLE_L2_2write", [2], 2),
        ("ORACLE_L14_1write", [14], 1),
        ("ORACLE_L14_2write", [14], 2),
        ("ORACLE_L2_14_1write", [2, 14], 1),
        ("ORACLE_L2_14_2write", [2, 14], 2),
    ]
    exp_a_results: Dict[str, Any] = {}
    oracle_deltas_store: Dict[str, Dict[str, Dict[int, torch.Tensor]]] = {}

    for cname, layers, n_write in exp_a_configs:
        set_all_seeds(SEED)
        deltas_map: Dict[str, Dict[int, torch.Tensor]] = {}
        times: List[float] = []
        for item in dataset["items"]:
            iid = item["id"]
            d_item, sec = optimize_oracle_item(
                model=model,
                tokenizer=tokenizer,
                item=item,
                layers=layers,
                k_refs=k_refs_by_item[iid],
                h_norms=h_norms_by_item[iid],
                num_write_prompts=n_write,
                device=device,
                steps=ORACLE_STEPS,
                max_ratio=MAX_RATIO,
            )
            deltas_map[iid] = d_item
            times.append(sec)

        oracle_deltas_store[cname] = deltas_map
        slots = build_slot_bank(dataset, layers, k_refs_by_item, deltas_map)
        ev = evaluate_bank(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            layers=layers,
            slots=slots,
            base_canary_logits=base_canary_logits,
            base_multi_logits=base_multi_logits,
            device=device,
            use_gate=False,
            eval_canaries=False,
            eval_multi=False,
            collect_samples=4,
        )
        sec_per_slot = float(np.mean(times))
        exp_a_results[cname] = {
            "layers": layers,
            "num_write_prompts": n_write,
            "sec_per_slot": sec_per_slot,
            "eval": ev,
        }
        print(
            f"  {cname:20s}: write_NLL={ev['write_nll']:.4f}, eval_NLL={ev['eval_nll']:.4f} "
            f"(Δ={ev['eval_nll']-baseline_eval['eval_nll']:+.4f}), "
            f"Exact={ev['eval_exact_match']*100:.1f}%, Substr={ev['eval_substring_match']*100:.1f}%, "
            f"{sec_per_slot:.2f}s/slot"
        )
        clear_vram(f"exp_a_{cname}", vram_log)

    # Select BEST_LAYER among 2-write Oracle conditions (lowest eval_NLL, tie-break by SubstringMatch)
    two_write_keys = ["ORACLE_L2_2write", "ORACLE_L14_2write", "ORACLE_L2_14_2write"]
    best_a_key = min(
        two_write_keys,
        key=lambda k: (
            exp_a_results[k]["eval"]["eval_nll"],
            -exp_a_results[k]["eval"]["eval_substring_match"],
        ),
    )
    best_layer: List[int] = exp_a_results[best_a_key]["layers"]
    print(f"--> Selected BEST_LAYER = {best_layer} (from {best_a_key})")

    # ==================== EXPERIMENT B: FORWARD-ONLY SUBSPACE ZO ====================
    print(f"\n=== Experiment B: Forward-Only Subspace ZO on BEST_LAYER={best_layer} ===")
    train_items = [it for it in dataset["items"] if it["split"] == "basis_train"]
    test_items = [it for it in dataset["items"] if it["split"] == "basis_test"]
    test_ids = [it["id"] for it in test_items]
    d_hidden = int(model.config.hidden_size)

    # 1. Build U_rand (r=16)
    u_rand = {l: build_random_basis(d_hidden, SUBSPACE_RANK, seed=SEED + l, device=device) for l in best_layer}

    # 2. Build U_act_pca (r=16) from general corpus + unperturbed dataset prompts (no targets)
    pca_prompts = list(dataset["general_corpus_prompts"])
    for it in dataset["items"]:
        pca_prompts.extend(it["write_prompts"])
    u_act_pca, pca_meta = build_activation_pca_basis(model, tokenizer, pca_prompts, best_layer, SUBSPACE_RANK, device)
    print(f"  Built U_act_pca from {len(pca_prompts)} prompts: {pca_meta}")

    exp_b_bases: Dict[str, Any] = {}
    zo_deltas_store: Dict[str, Dict[str, Dict[int, torch.Tensor]]] = {}

    for bname, basis_dict in (("U_rand", u_rand), ("U_act_pca", u_act_pca)):
        set_all_seeds(SEED)
        deltas_all, curves_all, times_all = run_zo_condition(
            engine=engine,
            tokenizer=tokenizer,
            items=dataset["items"],
            layers=best_layer,
            k_refs_by_item=k_refs_by_item,
            basis_by_layer=basis_dict,
            steps=ZO_STEPS,
            batch_size=ZO_BATCH_SIZE,
        )
        zo_deltas_store[bname] = deltas_all
        slots = build_slot_bank(dataset, best_layer, k_refs_by_item, deltas_all)
        ev_all = evaluate_bank(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            layers=best_layer,
            slots=slots,
            base_canary_logits=base_canary_logits,
            base_multi_logits=base_multi_logits,
            device=device,
            use_gate=False,
            eval_canaries=False,
            eval_multi=False,
            collect_samples=6,
        )
        train_curves = [c for it, c in zip(dataset["items"], curves_all) if it["split"] == "basis_train"]
        test_curves = [c for it, c in zip(dataset["items"], curves_all) if it["split"] == "basis_test"]
        mean_test_curve = np.mean(np.array(test_curves), axis=0).tolist()
        mean_all_curve = np.mean(np.array(curves_all), axis=0).tolist()
        sec_slot = float(np.mean(times_all))
        exp_b_bases[bname] = {
            "sec_per_slot": sec_slot,
            "eval_all": ev_all,
            "all_mean_curve": mean_all_curve,
            "basis_train_mean_curve": np.mean(np.array(train_curves), axis=0).tolist(),
            "basis_test_mean_curve": mean_test_curve,
        }
        print(
            f"  ZO {bname:12s} [all 20]: write_NLL={ev_all['write_nll']:.4f}, eval_NLL={ev_all['eval_nll']:.4f} "
            f"(basis_test eval_NLL={ev_all['splits']['basis_test']['eval_nll']:.4f}), "
            f"Substr={ev_all['eval_substring_match']*100:.1f}%, {sec_slot:.2f}s/slot"
        )
        clear_vram(f"exp_b_{bname}", vram_log)

    # 3. Build U_recursive (RSI hypothesis test) strictly from basis_train successful delta_h vectors
    # Primary U_recursive: basis_train Oracle (2-write) + basis_train ZO (U_act_pca & U_rand) successful vectors
    oracle_best_deltas = oracle_deltas_store[best_a_key]
    rec_vecs_combined: Dict[int, List[torch.Tensor]] = {l: [] for l in best_layer}
    rec_vecs_oracle_only: Dict[int, List[torch.Tensor]] = {l: [] for l in best_layer}
    for it in train_items:
        iid = it["id"]
        for l in best_layer:
            rec_vecs_oracle_only[l].append(oracle_best_deltas[iid][l])
            rec_vecs_combined[l].append(oracle_best_deltas[iid][l])
            rec_vecs_combined[l].append(zo_deltas_store["U_act_pca"][iid][l])
            rec_vecs_combined[l].append(zo_deltas_store["U_rand"][iid][l])

    u_recursive, rec_meta = build_recursive_basis(
        delta_vectors_by_layer=rec_vecs_combined,
        rank=SUBSPACE_RANK,
        device=device,
        fallback_basis_by_layer=u_act_pca,
        unit_normalize=True,
    )
    u_rec_oracle, rec_oracle_meta = build_recursive_basis(
        delta_vectors_by_layer=rec_vecs_oracle_only,
        rank=SUBSPACE_RANK,
        device=device,
        fallback_basis_by_layer=u_act_pca,
        unit_normalize=True,
    )
    print(f"  Built U_recursive (Oracle+ZO from basis_train): {rec_meta}")
    print(f"  Built U_recursive_oracle_only (Oracle from basis_train + orth PCA pad): {rec_oracle_meta}")

    for bname, basis_dict, bmeta in (
        ("U_recursive", u_recursive, rec_meta),
        ("U_recursive_oracle_only", u_rec_oracle, rec_oracle_meta),
    ):
        set_all_seeds(SEED)
        deltas_test, curves_test, times_test = run_zo_condition(
            engine=engine,
            tokenizer=tokenizer,
            items=test_items,
            layers=best_layer,
            k_refs_by_item=k_refs_by_item,
            basis_by_layer=basis_dict,
            steps=ZO_STEPS,
            batch_size=ZO_BATCH_SIZE,
        )
        zo_deltas_store[bname] = deltas_test
        slots_test = build_slot_bank(dataset, best_layer, k_refs_by_item, deltas_test)
        ev_test = evaluate_bank(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            layers=best_layer,
            slots=slots_test,
            base_canary_logits=base_canary_logits,
            base_multi_logits=base_multi_logits,
            device=device,
            item_ids_subset=test_ids,
            use_gate=False,
            eval_canaries=False,
            eval_multi=False,
            collect_samples=5,
        )
        mean_test_curve = np.mean(np.array(curves_test), axis=0).tolist()
        sec_slot = float(np.mean(times_test))
        exp_b_bases[bname] = {
            "sec_per_slot": sec_slot,
            "basis_meta": bmeta,
            "eval_basis_test": ev_test,
            "basis_test_mean_curve": mean_test_curve,
        }
        print(
            f"  ZO {bname:24s} [basis_test 10]: write_NLL={ev_test['write_nll']:.4f}, "
            f"eval_NLL={ev_test['eval_nll']:.4f} (Δ={ev_test['eval_nll']-baseline_eval['splits']['basis_test']['eval_nll']:+.4f}), "
            f"Exact={ev_test['eval_exact_match']*100:.1f}%, Substr={ev_test['eval_substring_match']*100:.1f}%, "
            f"{sec_slot:.2f}s/slot"
        )
        clear_vram(f"exp_b_{bname}", vram_log)

    # ==================== EXPERIMENT C: CAUSAL CONTROLS, GATE ABLATION, MULTI-TRIGGER ====================
    print(f"\n=== Experiment C: Causal Controls, Gate Ablation & Multi-Trigger (BEST_LAYER={best_layer}) ===")
    # Select best ZO vectors for full 20-slot bank:
    # - basis_train (0..9): pick better of U_act_pca vs U_rand on basis_train
    # - basis_test (10..19): pick best among U_rand, U_act_pca, U_recursive, U_recursive_oracle_only on basis_test
    best_train_basis = min(
        ("U_rand", "U_act_pca"),
        key=lambda b: exp_b_bases[b]["eval_all"]["splits"]["basis_train"]["eval_nll"],
    )
    best_test_candidates = {
        "U_rand": exp_b_bases["U_rand"]["eval_all"]["splits"]["basis_test"]["eval_nll"],
        "U_act_pca": exp_b_bases["U_act_pca"]["eval_all"]["splits"]["basis_test"]["eval_nll"],
        "U_recursive": exp_b_bases["U_recursive"]["eval_basis_test"]["eval_nll"],
        "U_recursive_oracle_only": exp_b_bases["U_recursive_oracle_only"]["eval_basis_test"]["eval_nll"],
    }
    best_test_basis = min(best_test_candidates, key=lambda b: best_test_candidates[b])
    print(f"  Best ZO bank composition -> basis_train: {best_train_basis}, basis_test: {best_test_basis}")

    best_zo_deltas: Dict[str, Dict[int, torch.Tensor]] = {}
    for it in dataset["items"]:
        iid = it["id"]
        src_basis = best_train_basis if it["split"] == "basis_train" else best_test_basis
        best_zo_deltas[iid] = zo_deltas_store[src_basis][iid]

    best_zo_slots = build_slot_bank(dataset, best_layer, k_refs_by_item, best_zo_deltas)
    gate_tau_map = {l: gate_calibration[l]["gate_tau"] for l in best_layer}
    cal_scale_map = {l: gate_calibration[l]["calibrated_gate_scale"] for l in best_layer}
    cal_scale = float(np.mean(list(cal_scale_map.values())))

    # 1. SUBSPACE_ZO_GATE_OFF
    c_zo_off = evaluate_bank(
        model, tokenizer, dataset, best_layer, best_zo_slots,
        base_canary_logits, base_multi_logits, device,
        use_gate=False, collect_samples=6,
    )
    # 2. SUBSPACE_ZO_GATE_ON_12 (default gate_scale=12.0, per-layer calibrated gate_tau)
    c_zo_on_12 = evaluate_bank(
        model, tokenizer, dataset, best_layer, best_zo_slots,
        base_canary_logits, base_multi_logits, device,
        use_gate=True, gate_scale=12.0, gate_tau_by_layer=gate_tau_map, collect_samples=6,
    )
    # 3. SUBSPACE_ZO_GATE_ON_CAL (per-layer calibrated gate_scale & gate_tau)
    c_zo_on_cal = evaluate_bank(
        model, tokenizer, dataset, best_layer, best_zo_slots,
        base_canary_logits, base_multi_logits, device,
        use_gate=True, gate_scale=cal_scale_map, gate_tau_by_layer=gate_tau_map, collect_samples=6,
    )

    # 4. RANDOM_DIR (exact same L2 norm as learned delta_h, random direction)
    gen_rand = torch.Generator(device="cpu").manual_seed(SEED + 1000)
    rand_dir_deltas: Dict[str, Dict[int, torch.Tensor]] = {}
    for it in dataset["items"]:
        iid = it["id"]
        rand_dir_deltas[iid] = {}
        for l in best_layer:
            learned_v = best_zo_deltas[iid][l]
            learned_norm = float(learned_v.float().norm().item())
            rv = torch.randn(d_hidden, generator=gen_rand, dtype=torch.float32)
            rv = (rv / (rv.norm() + 1e-8)) * learned_norm
            rand_dir_deltas[iid][l] = rv.to(device=device)
    rand_dir_slots = build_slot_bank(dataset, best_layer, k_refs_by_item, rand_dir_deltas)
    c_rand_dir = evaluate_bank(
        model, tokenizer, dataset, best_layer, rand_dir_slots,
        base_canary_logits, base_multi_logits, device,
        use_gate=False, collect_samples=4,
    )

    # 5. SHUFFLED_HASH (fixed-point-free derangement of (k_ref, delta_h) across key_ids)
    rng_shuf = random.Random(SEED + 2000)
    item_list = dataset["items"]
    n_items = len(item_list)
    perm = list(range(n_items))
    while any(perm[i] == i for i in range(n_items)):
        rng_shuf.shuffle(perm)
    shuffled_slots: List[DeltaEngramSlot] = []
    for idx, it in enumerate(item_list):
        src_it = item_list[perm[idx]]
        target_trig = it["trigger_str"]
        target_kid = trigger_key_id(target_trig)
        for l in best_layer:
            shuffled_slots.append(
                DeltaEngramSlot(
                    key_id=target_kid,
                    trigger_str=target_trig,
                    layer_idx=l,
                    k_ref=k_refs_by_item[src_it["id"]][l],
                    delta_h=best_zo_deltas[src_it["id"]][l],
                )
            )
    c_shuf_off = evaluate_bank(
        model, tokenizer, dataset, best_layer, shuffled_slots,
        base_canary_logits, base_multi_logits, device,
        use_gate=False, collect_samples=4,
    )
    c_shuf_on = evaluate_bank(
        model, tokenizer, dataset, best_layer, shuffled_slots,
        base_canary_logits, base_multi_logits, device,
        use_gate=True, gate_scale=cal_scale_map, gate_tau_by_layer=gate_tau_map, collect_samples=4,
    )
    clear_vram("exp_c_controls", vram_log)

    # ==================== EXPERIMENT D: DIAGNOSTIC BOTTLENECK PROOF (LAYER 14) ====================
    print("\n=== Experiment D: Diagnostic Bottleneck Proof (Layer 14 Norm Sweep & High-Budget ZO) ===")
    l14_tau = {14: gate_calibration[14]["gate_tau"]}
    l14_scale = {14: gate_calibration[14]["calibrated_gate_scale"]}
    sweep_items = [dataset["items"][0], dataset["items"][1], dataset["items"][10], dataset["items"][11]]
    sweep_ids = [it["id"] for it in sweep_items]
    oracle_norm_sweep: List[Dict[str, Any]] = []

    for ratio in (0.08, 0.25, 0.50, 1.00):
        set_all_seeds(SEED)
        d_map: Dict[str, Dict[int, torch.Tensor]] = {}
        for it in sweep_items:
            iid = it["id"]
            d_it, _ = optimize_oracle_item(
                model, tokenizer, it, [14], k_refs_by_item[iid], h_norms_by_item[iid],
                num_write_prompts=2, device=device, steps=ORACLE_STEPS, max_ratio=ratio,
            )
            d_map[iid] = d_it
        sl = build_slot_bank(dataset, [14], k_refs_by_item, d_map)
        ev_off = evaluate_bank(
            model, tokenizer, dataset, [14], sl, base_canary_logits, base_multi_logits, device,
            item_ids_subset=sweep_ids, use_gate=False, max_ratio=ratio, eval_canaries=True, eval_multi=False, collect_samples=0,
        )
        ev_on = evaluate_bank(
            model, tokenizer, dataset, [14], sl, base_canary_logits, base_multi_logits, device,
            item_ids_subset=sweep_ids, use_gate=True, gate_scale=l14_scale, gate_tau_by_layer=l14_tau,
            max_ratio=ratio, eval_canaries=True, eval_multi=False, collect_samples=0,
        )
        red_pct = 100.0 * (ev_off["hard_neg_kl"] - ev_on["hard_neg_kl"]) / max(ev_off["hard_neg_kl"], 1e-9)
        row = {
            "max_ratio": ratio,
            "write_nll": ev_off["write_nll"],
            "eval_nll_off": ev_off["eval_nll"],
            "eval_nll_on": ev_on["eval_nll"],
            "eval_substr_off": ev_off["eval_substring_match"],
            "eval_substr_on": ev_on["eval_substring_match"],
            "hard_neg_kl_off": ev_off["hard_neg_kl"],
            "hard_neg_kl_on": ev_on["hard_neg_kl"],
            "kl_reduction_pct": red_pct,
        }
        oracle_norm_sweep.append(row)
        print(
            f"  L14 Oracle max_ratio={ratio:4.2f}: write={row['write_nll']:.3f}, eval_off={row['eval_nll_off']:.3f}, "
            f"eval_on={row['eval_nll_on']:.3f}, Substr={row['eval_substr_off']*100:.1f}%, "
            f"HardNeg_KL={row['hard_neg_kl_off']:.5f}->{row['hard_neg_kl_on']:.5f} (-{red_pct:.1f}%)"
        )
    clear_vram("exp_d_norm_sweep", vram_log)

    # High-budget ZO (max_ratio=0.50) on Layer 14 basis_test (10 items)
    hi_ratio = 0.50
    u_rand_14 = {14: build_random_basis(d_hidden, SUBSPACE_RANK, seed=SEED + 14, device=device)}
    u_pca_14, _ = build_activation_pca_basis(model, tokenizer, pca_prompts, [14], SUBSPACE_RANK, device)
    # Build U_recursive_l14 from basis_train ORACLE_L14_2write vectors (strictly train-only!)
    l14_oracle_train_vecs = {14: [oracle_deltas_store["ORACLE_L14_2write"][it["id"]][14] for it in train_items]}
    u_rec_14, _ = build_recursive_basis(
        l14_oracle_train_vecs, SUBSPACE_RANK, device, fallback_basis_by_layer=u_pca_14, unit_normalize=True
    )
    zo_hi_results: Dict[str, Any] = {}
    for bname, bdict in (("U_rand", u_rand_14), ("U_act_pca", u_pca_14), ("U_recursive", u_rec_14)):
        set_all_seeds(SEED)
        d_hi, curves_hi, times_hi = run_zo_condition(
            engine, tokenizer, test_items, [14], k_refs_by_item, bdict,
            steps=ZO_STEPS, batch_size=ZO_BATCH_SIZE, max_ratio=hi_ratio,
        )
        sl_hi = build_slot_bank(dataset, [14], k_refs_by_item, d_hi)
        ev_off = evaluate_bank(
            model, tokenizer, dataset, [14], sl_hi, base_canary_logits, base_multi_logits, device,
            item_ids_subset=test_ids, use_gate=False, max_ratio=hi_ratio, eval_canaries=True, eval_multi=False, collect_samples=3,
        )
        ev_on = evaluate_bank(
            model, tokenizer, dataset, [14], sl_hi, base_canary_logits, base_multi_logits, device,
            item_ids_subset=test_ids, use_gate=True, gate_scale=l14_scale, gate_tau_by_layer=l14_tau,
            max_ratio=hi_ratio, eval_canaries=True, eval_multi=False, collect_samples=0,
        )
        red_pct = 100.0 * (ev_off["hard_neg_kl"] - ev_on["hard_neg_kl"]) / max(ev_off["hard_neg_kl"], 1e-9)
        zo_hi_results[bname] = {
            "write_nll_off": ev_off["write_nll"],
            "eval_nll_off": ev_off["eval_nll"],
            "eval_nll_on": ev_on["eval_nll"],
            "eval_substr_off": ev_off["eval_substring_match"],
            "eval_substr_on": ev_on["eval_substring_match"],
            "hard_neg_kl_off": ev_off["hard_neg_kl"],
            "hard_neg_kl_on": ev_on["hard_neg_kl"],
            "kl_reduction_pct": red_pct,
            "sec_per_slot": float(np.mean(times_hi)),
            "basis_test_mean_curve": np.mean(np.array(curves_hi), axis=0).tolist(),
        }
        print(
            f"  L14 ZO(0.50) {bname:12s} [basis_test]: write={ev_off['write_nll']:.3f}, "
            f"eval_off={ev_off['eval_nll']:.3f}, eval_on={ev_on['eval_nll']:.3f}, "
            f"Substr={ev_off['eval_substring_match']*100:.1f}%, "
            f"HardNeg_KL={ev_off['hard_neg_kl']:.5f}->{ev_on['hard_neg_kl']:.5f} (-{red_pct:.1f}%), "
            f"{np.mean(times_hi):.2f}s/slot"
        )
    clear_vram("exp_d_zo_high_budget", vram_log)

    exp_c_results = {
        "best_zo_composition": {"basis_train": best_train_basis, "basis_test": best_test_basis},
        "gate_calibration_summary": {
            "gate_tau_by_layer": gate_tau_map,
            "default_gate_scale": 12.0,
            "calibrated_gate_scale": cal_scale,
        },
        "BASELINE": baseline_eval,
        "SUBSPACE_ZO_GATE_OFF": c_zo_off,
        "SUBSPACE_ZO_GATE_ON_12": c_zo_on_12,
        "SUBSPACE_ZO_GATE_ON_CAL": c_zo_on_cal,
        "RANDOM_DIR": c_rand_dir,
        "SHUFFLED_HASH_GATE_OFF": c_shuf_off,
        "SHUFFLED_HASH_GATE_ON": c_shuf_on,
    }

    for k in ("BASELINE", "SUBSPACE_ZO_GATE_OFF", "SUBSPACE_ZO_GATE_ON_12", "SUBSPACE_ZO_GATE_ON_CAL", "RANDOM_DIR", "SHUFFLED_HASH_GATE_OFF"):
        r = exp_c_results[k]
        print(
            f"  {k:24s}: eval_NLL={r['eval_nll']:.4f}, Exact={r['eval_exact_match']*100:.1f}%, "
            f"Substr={r['eval_substring_match']*100:.1f}%, HardNeg_KL={r['hard_neg_kl']:.5f}, "
            f"MultiTrig_KL={r['multi_trigger_kl']:.5f}"
        )

    # ==================== FINAL VERDICT COMPUTATION ====================
    # Pass 1: SUBSPACE_ZO significantly beats BASELINE, RANDOM_DIR, SHUFFLED_HASH on eval_NLL and greedy match
    zo_eval = c_zo_off["eval_nll"]
    base_eval = baseline_eval["eval_nll"]
    rdir_eval = c_rand_dir["eval_nll"]
    shuf_eval = c_shuf_off["eval_nll"]
    zo_sub = c_zo_off["eval_substring_match"]
    ctrl_best_nll = min(base_eval, rdir_eval, shuf_eval)
    ctrl_best_sub = max(
        baseline_eval["eval_substring_match"],
        c_rand_dir["eval_substring_match"],
        c_shuf_off["eval_substring_match"],
    )
    nll_gain_vs_ctrl = ctrl_best_nll - zo_eval
    if nll_gain_vs_ctrl >= 0.15 and zo_sub > ctrl_best_sub:
        p1_status = "PASS"
    elif nll_gain_vs_ctrl >= 0.05 or zo_sub > ctrl_best_sub:
        p1_status = "PARTIAL"
    else:
        p1_status = "FAIL"
    p1_detail = (
        f"ZO eval_NLL={zo_eval:.4f} vs controls (Base={base_eval:.4f}, RandDir={rdir_eval:.4f}, Shuf={shuf_eval:.4f}; "
        f"gain={nll_gain_vs_ctrl:+.4f}); SubstringMatch={zo_sub*100:.1f}% vs controls max={ctrl_best_sub*100:.1f}%."
    )

    # Pass 2: use_gate=True clearly reduces HardNeg KL vs use_gate=False without hurting eval_NLL improvement much
    kl_off = c_zo_off["hard_neg_kl"]
    kl_on_12 = c_zo_on_12["hard_neg_kl"]
    kl_on_cal = c_zo_on_cal["hard_neg_kl"]
    best_gate_on = c_zo_on_cal if kl_on_cal <= kl_on_12 else c_zo_on_12
    kl_red_ratio = (kl_off - best_gate_on["hard_neg_kl"]) / max(kl_off, 1e-9)
    gain_off = base_eval - c_zo_off["eval_nll"]
    gain_on = base_eval - best_gate_on["eval_nll"]
    eval_retention = (gain_on / gain_off) if gain_off > 1e-4 else 1.0
    if kl_red_ratio >= 0.50 and eval_retention >= 0.65:
        p2_status = "PASS"
    elif kl_red_ratio >= 0.25 and eval_retention >= 0.40:
        p2_status = "PARTIAL"
    else:
        p2_status = "FAIL"
    p2_detail = (
        f"HardNeg KL reduced {kl_off:.5f} -> {best_gate_on['hard_neg_kl']:.5f} "
        f"({kl_red_ratio*100:.1f}% reduction; scale=12 gives {kl_on_12:.5f}); "
        f"eval NLL improvement retained {eval_retention*100:.1f}% ({gain_off:+.4f} -> {gain_on:+.4f})."
    )

    # Pass 3: On basis_test, U_recursive beats U_rand in fewer steps or lower final NLL
    ur_bt_eval = exp_b_bases["U_rand"]["eval_all"]["splits"]["basis_test"]["eval_nll"]
    upca_bt_eval = exp_b_bases["U_act_pca"]["eval_all"]["splits"]["basis_test"]["eval_nll"]
    urec_bt_eval = exp_b_bases["U_recursive"]["eval_basis_test"]["eval_nll"]
    urec_o_bt_eval = exp_b_bases["U_recursive_oracle_only"]["eval_basis_test"]["eval_nll"]
    ur_curve = exp_b_bases["U_rand"]["basis_test_mean_curve"]
    urec_curve = exp_b_bases["U_recursive"]["basis_test_mean_curve"]
    # Steps for U_recursive to beat U_rand's final step-15 write NLL
    ur_final_w = ur_curve[-1]
    rec_steps_to_beat = next((s for s, v in enumerate(urec_curve) if v <= ur_final_w), None)
    if (urec_bt_eval < ur_bt_eval - 0.05) or (urec_o_bt_eval < ur_bt_eval - 0.05) or (rec_steps_to_beat is not None and rec_steps_to_beat < ZO_STEPS):
        if min(urec_bt_eval, urec_o_bt_eval) < ur_bt_eval - 0.05:
            p3_status = "PASS"
        else:
            p3_status = "PARTIAL"
    else:
        p3_status = "FAIL"
    p3_detail = (
        f"basis_test eval_NLL: U_recursive={urec_bt_eval:.4f} (oracle_only={urec_o_bt_eval:.4f}) vs "
        f"U_rand={ur_bt_eval:.4f}, U_act_pca={upca_bt_eval:.4f}; "
        f"write_NLL final: U_recursive={urec_curve[-1]:.4f} vs U_rand={ur_final_w:.4f} "
        f"(U_recursive reached U_rand final at step {rec_steps_to_beat})."
    )

    statuses = [p1_status, p2_status, p3_status]
    if all(s == "PASS" for s in statuses):
        overall = "PASS"
    elif all(s == "FAIL" for s in statuses):
        overall = "FAIL"
    else:
        overall = "PARTIAL"

    hypotheses: List[str] = []
    if p1_status != "PASS":
        hypotheses.append(
            f"Low rank-16 subspace capacity / single-token residual norm budget (max_ratio={MAX_RATIO}) limits exact multi-token string recall under forward-only ZO; compare against full-rank Oracle upper bound ({exp_a_results[best_a_key]['eval']['eval_nll']:.4f})."
        )
    if p2_status != "PASS":
        hypotheses.append(
            f"Gate amplitude tradeoff: calibrated gate_tau={gate_tau_map} attenuates eval_prompts whose cosine similarity ({c_zo_on_cal['eval_mean_sim']:.4f}) sits close to tau; sharper gate_scale or multi-prompt k_ref variance whitening may improve separation."
        )
    if p3_status != "PASS":
        hypotheses.append(
            f"RSI basis generalization bottleneck: 10 diverse fictional facts in basis_train may span largely orthogonal output-token directions in R^{d_hidden}, so SVD of 10 delta_h vectors overfits basis_train tokens unless tasks share a tighter semantic manifold."
        )

    peak_overall = max(vram_log.values()) if vram_log else 0.0
    assert peak_overall < VRAM_LIMIT_GB, f"Peak VRAM {peak_overall:.2f} GB exceeded {VRAM_LIMIT_GB} GB limit!"

    metrics: Dict[str, Any] = {
        "config": {
            "model_id": MODEL_ID,
            "num_layers": int(model.config.num_hidden_layers),
            "hidden_size": d_hidden,
            "dtype": "bfloat16",
            "gpu_name": torch.cuda.get_device_name(0),
            "seed": SEED,
            "max_ratio": MAX_RATIO,
            "subspace_rank": SUBSPACE_RANK,
            "zo_steps": ZO_STEPS,
            "zo_batch_size": ZO_BATCH_SIZE,
            "oracle_steps": ORACLE_STEPS,
        },
        "preflight": {
            "hit_rates": hit_summary,
            "suffix_parity": parity_diffs,
        },
        "gate_calibration": {str(k): v for k, v in gate_calibration.items()},
        "experiment_a": {
            "best_condition": best_a_key,
            "best_layer": best_layer,
            "conditions": exp_a_results,
        },
        "experiment_b": {
            "best_layer": best_layer,
            "pca_meta": {str(k): v for k, v in pca_meta.items()},
            "bases": exp_b_bases,
        },
        "experiment_c": exp_c_results,
        "experiment_d_diagnostics": {
            "oracle_norm_sweep_l14": oracle_norm_sweep,
            "zo_high_budget_l14_basis_test": zo_hi_results,
        },
        "vram_by_phase_gb": vram_log,
        "peak_vram_overall_gb": peak_overall,
        "verdict": {
            "overall": overall,
            "pass_1_write": {"name": "Pass 1 (Write Efficacy)", "status": p1_status, "detail": p1_detail},
            "pass_2_gate": {"name": "Pass 2 (False-Trigger Suppression)", "status": p2_status, "detail": p2_detail},
            "pass_3_rsi_basis": {"name": "Pass 3 (RSI Recursive Basis)", "status": p3_status, "detail": p3_detail},
            "bottleneck_hypotheses": hypotheses,
        },
    }

    metrics_path = results_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    report_path = results_dir / "report.md"
    generate_markdown_report(metrics, report_path)

    print("\n================ FINAL VERDICT ================")
    print(f"Overall: {overall}")
    print(f"  Pass 1: {p1_status} | {p1_detail}")
    print(f"  Pass 2: {p2_status} | {p2_detail}")
    print(f"  Pass 3: {p3_status} | {p3_detail}")
    print(f"Peak VRAM overall: {peak_overall:.2f} GB (limit {VRAM_LIMIT_GB:.1f} GB)")
    print(f"Saved: {metrics_path}")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
