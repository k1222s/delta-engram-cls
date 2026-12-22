"""Delta-Engram PoC v2.5 — Layer 14 High-Norm Causal Verification (max_ratio = 0.50 / 0.75).

Answers three decisive questions on Layer 14 (L_inj = [14]):
  1. Trigger-Specific Memory vs Shared Style Bias:
     Compares BASELINE, ZO_U_recursive (Gate OFF/ON), SHUFFLED_HASH (Gate OFF/ON),
     and RANDOM_DIR across max_ratio in {0.50, 0.75} and subspace rank r in {16, 32}
     on split='basis_test' (10 items).
  2. Key-Token Granularity & 4-Write-Prompt Spot Check:
     Measures Key_NLL, Key_Top5_Acc, Key_Top1_Acc strictly on the unique factual key_fact
     tokens, prints greedy generation samples, and tests 2-write vs 4-write prompts on
     2 basis_test items (Oracle & ZO) to test overfitting reduction and SubstringMatch lift.
  3. High-Norm Multi-Trigger Interference:
     Loads all 20 ZO slots simultaneously at max_ratio = 0.50 and 0.75 (Gate ON & OFF)
     and evaluates all 5 multi_trigger_prompts (KL, NLL, rep3, actual generated text).

Outputs:
  - results/metrics_v2_5.json
  - results/report_v2_5.md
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
from run_experiments import (
    MODEL_ID,
    SEED,
    VRAM_LIMIT_GB,
    ZO_BATCH_SIZE,
    ZO_STEPS,
    build_slot_bank,
    calibrate_gate_params,
    check_exact_and_substring_match,
    clear_vram,
    compute_nll_with_hook,
    compute_repetition_rate,
    greedy_generate_with_hook,
    kl_divergence_from_logits,
    optimize_oracle_item,
    run_zo_condition,
    set_all_seeds,
    tokenize_prompt_and_target,
)
from suffix_cache import SuffixOnlyEngine
from zo_optimizer import (
    build_activation_pca_basis,
    build_recursive_basis,
)


LAYER = 14
LAYERS = [LAYER]
ORACLE_STEPS_V25 = 35

# Extra 2 write prompts (total 4 diverse write prompts, strictly disjoint from eval_prompts)
# for the 4-write-prompt spot check on 2 representative basis_test items.
EXTRA_WRITE_PROMPTS: Dict[str, List[str]] = {
    "item_11": [
        "Service Manual (Networking): Every albatross_rpc_v6 listener socket initializes on",
        "Deployment FAQ: Which endpoint parameters are hardcoded for albatross_rpc_v6? It uses",
    ],
    "item_14": [
        "Embedded Firmware Note: When a board halts with FAULT_CINDER_419 after boot, immediately",
        "Hardware Escalation Guide: The standard recovery sequence for FAULT_CINDER_419 is to",
    ],
}


def find_key_token_indices_in_target(
    tokenizer: Any,
    prompt: str,
    target_text: str,
    key_fact: str,
) -> List[int]:
    """Locate exact token indices inside target_ids corresponding to key_fact substring."""
    full_text = prompt + target_text
    prompt_len_chars = len(prompt)
    key_start_in_target = target_text.find(key_fact)
    assert key_start_in_target != -1, f"key_fact {key_fact!r} not found in target_text {target_text!r}"
    key_start_char = prompt_len_chars + key_start_in_target
    key_end_char = key_start_char + len(key_fact)

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
    full_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    assert full_ids[: len(prompt_ids)] == prompt_ids, "Prompt/target boundary mismatch"

    key_target_indices: List[int] = []
    for tok_idx in range(len(prompt_ids), len(full_ids)):
        s_c, e_c = offsets[tok_idx]
        if s_c == e_c:
            continue
        if s_c < key_end_char and e_c > key_start_char:
            key_target_indices.append(tok_idx - len(prompt_ids))

    assert len(key_target_indices) > 0, (
        f"Failed to map key_fact {key_fact!r} to target tokens in {target_text!r}"
    )
    return key_target_indices


def compute_key_token_metrics(
    target_logits: torch.Tensor,  # [T_tgt, V]
    target_ids: Sequence[int],
    key_indices: Sequence[int],
) -> Tuple[float, float, float]:
    """Return (Key_NLL, Key_Top5_Acc, Key_Top1_Acc) strictly over key_indices."""
    idx_t = torch.tensor(list(key_indices), dtype=torch.long, device=target_logits.device)
    key_logits = target_logits[idx_t].float()  # [T_key, V]
    key_tgts = torch.tensor([target_ids[i] for i in key_indices], dtype=torch.long, device=target_logits.device)

    key_nll = float(F.cross_entropy(key_logits, key_tgts).item())
    top5 = torch.topk(key_logits, k=5, dim=-1).indices  # [T_key, 5]
    top5_hit = (top5 == key_tgts.unsqueeze(-1)).any(dim=-1).float().mean().item()
    top1_hit = (top5[:, 0] == key_tgts).float().mean().item()
    return key_nll, float(top5_hit), float(top1_hit)


@torch.no_grad()
def evaluate_v25_condition(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[Dict[str, Any]],
    slots: Sequence[DeltaEngramSlot],
    base_canary_logits: Dict[str, torch.Tensor],
    device: torch.device,
    max_ratio: float,
    use_gate: bool,
    gate_scale: float,
    gate_tau: float,
    collect_samples: int = 5,
    eval_canaries: bool = True,
) -> Dict[str, Any]:
    """Evaluate write/eval NLL, Key_NLL, Key_Top5_Acc, Key_Top1_Acc, Greedy Match, and HardNeg KL."""
    write_nlls, eval_nlls = [], []
    write_key_nlls, eval_key_nlls = [], []
    eval_key_top5, eval_key_top1 = [], []
    eval_exact, eval_substr = [], []
    eval_gates, eval_sims = [], []
    canary_kls, canary_gates, canary_sims = [], [], []
    samples: List[Dict[str, Any]] = []

    hm = DeltaEngramHookManager(
        model,
        LAYERS,
        max_ratio=max_ratio,
        use_gate=use_gate,
        gate_scale=gate_scale,
        gate_tau=gate_tau,
    )
    hm.record_diagnostics = True
    for s in slots:
        hm.add_slot(s)

    with hm:
        for item in items:
            iid = item["id"]
            tr = item["trigger_str"]
            kid = trigger_key_id(tr)

            # Write prompts
            for pr in item["write_prompts"]:
                p_ids, t_ids, evs = tokenize_prompt_and_target(tokenizer, pr, item["target_text"], [tr])
                key_idx = find_key_token_indices_in_target(tokenizer, pr, item["target_text"], item["key_fact"])
                loss, logits = compute_nll_with_hook(model, p_ids, t_ids, hm, [(evs[0][0], kid)], device)
                knll, _, _ = compute_key_token_metrics(logits, t_ids, key_idx)
                write_nlls.append(float(loss.item()))
                write_key_nlls.append(knll)

            # Eval prompts
            for p_idx, pr in enumerate(item["eval_prompts"]):
                p_ids, t_ids, evs = tokenize_prompt_and_target(tokenizer, pr, item["target_text"], [tr])
                key_idx = find_key_token_indices_in_target(tokenizer, pr, item["target_text"], item["key_fact"])
                loss, logits = compute_nll_with_hook(model, p_ids, t_ids, hm, [(evs[0][0], kid)], device)
                knll, kt5, kt1 = compute_key_token_metrics(logits, t_ids, key_idx)
                eval_nlls.append(float(loss.item()))
                eval_key_nlls.append(knll)
                eval_key_top5.append(kt5)
                eval_key_top1.append(kt1)
                for d in hm.diagnostics:
                    eval_sims.append(d.sim)
                    eval_gates.append(d.gate)

                gen = greedy_generate_with_hook(
                    model, tokenizer, p_ids, len(t_ids) + 4, hm, [(evs[0][0], kid)], device
                )
                ex, sub = check_exact_and_substring_match(gen, item["target_text"], item["key_fact"])
                eval_exact.append(1.0 if ex else 0.0)
                eval_substr.append(1.0 if sub else 0.0)

                if len(samples) < collect_samples and p_idx == 0:
                    samples.append(
                        {
                            "item_id": iid,
                            "trigger": tr,
                            "prompt": pr,
                            "target": item["target_text"],
                            "key_fact": item["key_fact"],
                            "generated": gen,
                            "eval_nll": round(float(loss.item()), 4),
                            "key_nll": round(knll, 4),
                            "key_top5": round(kt5, 4),
                            "exact": ex,
                            "substr": sub,
                        }
                    )

            # Hard Negative Canary
            if eval_canaries:
                c_pr = item["hard_negative_canary"]["prompt"]
                c_cont = item["hard_negative_canary"]["continuation"]
                c_p_ids, c_t_ids, c_evs = tokenize_prompt_and_target(tokenizer, c_pr, c_cont, [tr])
                _, patched_logits = compute_nll_with_hook(model, c_p_ids, c_t_ids, hm, [(c_evs[0][0], kid)], device)
                canary_kls.append(kl_divergence_from_logits(base_canary_logits[iid], patched_logits))
                for d in hm.diagnostics:
                    canary_sims.append(d.sim)
                    canary_gates.append(d.gate)

    def _m(xs: List[float]) -> Optional[float]:
        return float(np.mean(xs)) if xs else None

    return {
        "write_nll": _m(write_nlls),
        "write_key_nll": _m(write_key_nlls),
        "eval_nll": _m(eval_nlls),
        "eval_key_nll": _m(eval_key_nlls),
        "eval_key_top5_acc": _m(eval_key_top5),
        "eval_key_top1_acc": _m(eval_key_top1),
        "eval_exact_match": _m(eval_exact),
        "eval_substring_match": _m(eval_substr),
        "eval_mean_sim": _m(eval_sims),
        "eval_mean_gate": _m(eval_gates),
        "hard_neg_kl": _m(canary_kls),
        "hard_neg_mean_sim": _m(canary_sims),
        "hard_neg_mean_gate": _m(canary_gates),
        "samples": samples,
    }


@torch.no_grad()
def evaluate_multi_trigger_v25(
    model: nn.Module,
    tokenizer: Any,
    dataset: Dict[str, Any],
    slots: Sequence[DeltaEngramSlot],
    base_multi_logits: Dict[str, torch.Tensor],
    device: torch.device,
    max_ratio: float,
    use_gate: bool,
    gate_scale: float,
    gate_tau: float,
) -> Dict[str, Any]:
    all_trigs = [it["trigger_str"] for it in dataset["items"]]
    hm = DeltaEngramHookManager(
        model, LAYERS, max_ratio=max_ratio, use_gate=use_gate, gate_scale=gate_scale, gate_tau=gate_tau
    )
    hm.record_diagnostics = True
    for s in slots:
        hm.add_slot(s)

    nlls, kls, rep3s, gates, sims = [], [], [], [], []
    per_prompt: List[Dict[str, Any]] = []
    with hm:
        for m_item in dataset["multi_trigger_prompts"]:
            mid = m_item["id"]
            m_p_ids, m_t_ids, m_evs = tokenize_prompt_and_target(
                tokenizer, m_item["prompt"], m_item["continuation"], all_trigs
            )
            ev_pairs = [(t, k) for t, k, _ in m_evs]
            loss, patched_logits = compute_nll_with_hook(model, m_p_ids, m_t_ids, hm, ev_pairs, device)
            p_gates = [d.gate for d in hm.diagnostics]
            p_sims = [d.sim for d in hm.diagnostics]
            gates.extend(p_gates)
            sims.extend(p_sims)
            kl = kl_divergence_from_logits(base_multi_logits[mid], patched_logits)
            gen = greedy_generate_with_hook(model, tokenizer, m_p_ids, 28, hm, ev_pairs, device)
            rep3 = compute_repetition_rate(gen, n=3)
            nlls.append(float(loss.item()))
            kls.append(kl)
            rep3s.append(rep3)
            per_prompt.append(
                {
                    "id": mid,
                    "triggers": m_item["triggers"],
                    "active_slots_fired": len(p_gates),
                    "mean_sim": round(float(np.mean(p_sims)), 4) if p_sims else None,
                    "mean_gate": round(float(np.mean(p_gates)), 4) if p_gates else None,
                    "nll": round(float(loss.item()), 4),
                    "kl": round(kl, 6),
                    "rep3": round(rep3, 4),
                    "generated": gen,
                }
            )

    return {
        "mean_nll": float(np.mean(nlls)),
        "mean_kl": float(np.mean(kls)),
        "max_kl": float(np.max(kls)),
        "mean_rep3": float(np.mean(rep3s)),
        "max_rep3": float(np.max(rep3s)),
        "mean_sim": float(np.mean(sims)) if sims else None,
        "mean_gate": float(np.mean(gates)) if gates else None,
        "prompts": per_prompt,
    }


def make_shuffled_slots(
    items: Sequence[Dict[str, Any]],
    k_refs_by_item: Dict[str, Dict[int, torch.Tensor]],
    deltas_by_item: Dict[str, Dict[int, torch.Tensor]],
    seed: int,
) -> List[DeltaEngramSlot]:
    """Create fixed-point-free derangement of (k_ref, delta_h) across items."""
    rng = random.Random(seed)
    n = len(items)
    perm = list(range(n))
    while any(perm[i] == i for i in range(n)):
        rng.shuffle(perm)
    out: List[DeltaEngramSlot] = []
    for idx, it in enumerate(items):
        src = items[perm[idx]]
        tr = it["trigger_str"]
        kid = trigger_key_id(tr)
        out.append(
            DeltaEngramSlot(
                key_id=kid,
                trigger_str=tr,
                layer_idx=LAYER,
                k_ref=k_refs_by_item[src["id"]][LAYER],
                delta_h=deltas_by_item[src["id"]][LAYER],
            )
        )
    return out


def make_random_dir_slots(
    items: Sequence[Dict[str, Any]],
    k_refs_by_item: Dict[str, Dict[int, torch.Tensor]],
    deltas_by_item: Dict[str, Dict[int, torch.Tensor]],
    d_hidden: int,
    seed: int,
    device: torch.device,
) -> List[DeltaEngramSlot]:
    """Create random-direction delta_h vectors matched to exact L2 norm of learned delta_h."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out: List[DeltaEngramSlot] = []
    for it in items:
        iid = it["id"]
        tr = it["trigger_str"]
        kid = trigger_key_id(tr)
        norm = float(deltas_by_item[iid][LAYER].float().norm().item())
        rv = torch.randn(d_hidden, generator=gen, dtype=torch.float32)
        rv = (rv / (rv.norm() + 1e-8)) * norm
        out.append(
            DeltaEngramSlot(
                key_id=kid,
                trigger_str=tr,
                layer_idx=LAYER,
                k_ref=k_refs_by_item[iid][LAYER],
                delta_h=rv.to(device=device),
            )
        )
    return out


def render_report_v25(metrics: Dict[str, Any], out_path: Path) -> None:
    def _f(v: Optional[float], d: int = 4) -> str:
        return "-" if v is None else f"{v:.{d}f}"

    def _p(v: Optional[float]) -> str:
        return "-" if v is None else f"{v * 100:.1f}%"

    lines: List[str] = []
    lines.append("# Delta-Engram PoC v2.5 — Layer 14 High-Norm Causal Verification Report")
    lines.append("")
    cfg = metrics["config"]
    lines.append("## 1. Experiment Configuration")
    lines.append(f"- **Model**: `{cfg['model_id']}` (frozen `bfloat16`), **Layer**: `L_inj = [14]`")
    lines.append(
        f"- **Gate Calibration (Layer 14)**: `gate_tau = {cfg['gate_tau']:.4f}`, `gate_scale = {cfg['gate_scale']:.1f}`, "
        f"`mean ||h[t_trig]|| = {cfg['mean_h_norm']:.2f}`"
    )
    lines.append(
        f"- **Target Split**: `split='basis_test'` (10 items, 20 `eval_prompts`, 10 `hard_negative_canaries`), "
        f"`U_recursive` built strictly from `basis_train` (10 Oracle vectors at L14 + orthogonalized sink-free `U_act_pca`)"
    )
    lines.append(
        f"- **Runtime & VRAM**: Total elapsed **{metrics['elapsed_total_sec']:.1f}s** | Peak VRAM **{metrics['peak_vram_overall_gb']:.2f} GB** (limit {VRAM_LIMIT_GB:.1f} GB)"
    )
    lines.append("")

    base = metrics["baseline_basis_test"]
    lines.append("## 2. High-Norm Causal Control Matrix (`split='basis_test'`, Layer 14)")
    lines.append(
        "Decomposes every `ZO_U_recursive` gain into **Shared Style/Domain Bias** (`BASELINE - SHUFFLED_HASH`) "
        "vs **Trigger-Specific Memory** (`SHUFFLED_HASH - ZO_U_recursive`)."
    )
    lines.append("")

    for key, block in metrics["causal_matrix"].items():
        r_val = block["max_ratio"]
        rank = block["rank"]
        lines.append(f"### 2.{list(metrics['causal_matrix'].keys()).index(key)+1} Condition: `max_ratio = {r_val:.2f}`, `r = {rank}` ({block['sec_per_slot']:.2f}s/slot)")
        lines.append("| Condition | Gate | Write NLL | Eval NLL (Δ vs Base) | Key NLL (Δ vs Base) | Key Top-5 Acc | Key Top-1 Acc | Eval Substr | HardNeg KL |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")

        rows = [
            ("BASELINE", "OFF", base),
            ("ZO_U_recursive", "OFF", block["ZO_U_recursive_GATE_OFF"]),
            ("ZO_U_recursive", "ON", block["ZO_U_recursive_GATE_ON"]),
            ("SHUFFLED_HASH", "OFF", block["SHUFFLED_HASH_GATE_OFF"]),
            ("SHUFFLED_HASH", "ON", block["SHUFFLED_HASH_GATE_ON"]),
            ("RANDOM_DIR", "OFF", block["RANDOM_DIR"]),
        ]
        for cname, gstr, r in rows:
            d_ev = r["eval_nll"] - base["eval_nll"]
            d_kn = r["eval_key_nll"] - base["eval_key_nll"]
            lines.append(
                f"| `{cname}` | {gstr} | {_f(r['write_nll'])} | {_f(r['eval_nll'])} ({d_ev:+.4f}) | "
                f"{_f(r['eval_key_nll'])} ({d_kn:+.4f}) | {_p(r['eval_key_top5_acc'])} | {_p(r['eval_key_top1_acc'])} | "
                f"{_p(r['eval_substring_match'])} | {_f(r['hard_neg_kl'], 5)} |"
            )
        dec = block["causal_decomposition"]
        lines.append("")
        lines.append(
            f"- **Full Eval NLL Decomposition (Gate OFF)**: Total Gain = `{dec['eval_total_gain']:+.4f}` = "
            f"**Style Bias** (`{dec['eval_style_bias']:+.4f}`, {dec['eval_style_share_pct']:.1f}%) + "
            f"**Trigger-Specific** (`{dec['eval_specific_gain']:+.4f}`, {dec['eval_specific_share_pct']:.1f}%)"
        )
        lines.append(
            f"- **Key-Token NLL Decomposition (Gate OFF)**: Total Gain = `{dec['key_total_gain']:+.4f}` = "
            f"**Style Bias** (`{dec['key_style_bias']:+.4f}`) + "
            f"**Trigger-Specific** (`{dec['key_specific_gain']:+.4f}`)"
        )
        lines.append(
            f"- **HardNeg KL Gate Suppression**: `{block['ZO_U_recursive_GATE_OFF']['hard_neg_kl']:.5f}` → "
            f"`{block['ZO_U_recursive_GATE_ON']['hard_neg_kl']:.5f}` (**-{dec['hardneg_kl_reduction_pct']:.1f}%**)"
        )
        lines.append("")

    lines.append("## 3. Qualitative Greedy Generation Samples (`max_ratio = 0.50` & `0.75`, `r = 16`)")
    base_smap = {s["item_id"]: s for s in base["samples"]}
    for cfg_key in ("ratio0.50_r16", "ratio0.75_r16"):
        if cfg_key not in metrics["causal_matrix"]:
            continue
        blk = metrics["causal_matrix"][cfg_key]
        shuf_smap = {s["item_id"]: s for s in blk["SHUFFLED_HASH_GATE_OFF"]["samples"]}
        lines.append(f"### Samples: `{cfg_key}`")
        for s in blk["ZO_U_recursive_GATE_OFF"]["samples"][:4]:
            bs = base_smap[s["item_id"]]
            ss = shuf_smap[s["item_id"]]
            lines.append(f"- **`{s['item_id']}` (`{s['trigger']}`)** | Target: `{s['target'].strip()}` | Key: `{s['key_fact']}`")
            lines.append(f"  - `BASELINE` (Eval={bs['eval_nll']}, Key={bs['key_nll']}): `{bs['generated'].strip()}`")
            lines.append(f"  - `ZO_U_recursive` (Eval={s['eval_nll']}, Key={s['key_nll']}, Top5={s['key_top5']}, Substr={s['substr']}): `{s['generated'].strip()}`")
            lines.append(f"  - `SHUFFLED_HASH` (Eval={ss['eval_nll']}, Key={ss['key_nll']}, Top5={ss['key_top5']}): `{ss['generated'].strip()}`")
        lines.append("")

    lines.append("## 4. Four-Write-Prompt Spot Check (2-Write vs 4-Write on `item_11` & `item_14`)")
    lines.append("| Method | `max_ratio` | Write Prompts | Write NLL | Eval NLL | Key NLL | Key Top-5 Acc | Eval Substr | Sample (`item_11` / `item_14`) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in metrics["four_write_spot_check"]:
        samp_txt = " // ".join(f"{s['item_id']}: `{s['generated'].strip()[:45]}`" for s in row["samples"])
        lines.append(
            f"| `{row['method']}` | {row['max_ratio']:.2f} | {row['num_write_prompts']} | "
            f"{_f(row['write_nll'])} | {_f(row['eval_nll'])} | {_f(row['eval_key_nll'])} | "
            f"{_p(row['eval_key_top5_acc'])} | {_p(row['eval_substring_match'])} | {samp_txt} |"
        )
    lines.append("")

    lines.append("## 5. High-Norm Multi-Trigger Interference Check (All 20 ZO Slots Active, 3 Triggers/Prompt)")
    lines.append("| Condition | Gate | Mean NLL | Mean KL | Max KL | Mean Rep3 | Max Rep3 | Mean Gate (3 trigs) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| `BASELINE` | OFF | {_f(metrics['multi_trigger']['BASELINE']['mean_nll'])} | 0.00000 | 0.00000 | "
        f"{_f(metrics['multi_trigger']['BASELINE']['mean_rep3'])} | {_f(metrics['multi_trigger']['BASELINE']['max_rep3'])} | - |"
    )
    for mkey in ("ratio0.50_GATE_ON", "ratio0.50_GATE_OFF", "ratio0.75_GATE_ON", "ratio0.75_GATE_OFF"):
        mr = metrics["multi_trigger"][mkey]
        g_lbl = "ON" if "GATE_ON" in mkey else "OFF"
        lines.append(
            f"| `{mkey}` | {g_lbl} | {_f(mr['mean_nll'])} | {_f(mr['mean_kl'], 5)} | {_f(mr['max_kl'], 5)} | "
            f"{_f(mr['mean_rep3'])} | {_f(mr['max_rep3'])} | {_f(mr['mean_gate'])} |"
        )
    lines.append("")
    for mkey in ("ratio0.50_GATE_ON", "ratio0.75_GATE_ON"):
        lines.append(f"### Multi-Trigger Generated Texts (`{mkey}`)")
        for mp in metrics["multi_trigger"][mkey]["prompts"]:
            lines.append(
                f"- **`{mp['id']}`** ({', '.join(mp['triggers'])}): fired={mp['active_slots_fired']}, "
                f"sim={mp['mean_sim']}, gate={mp['mean_gate']}, KL=`{mp['kl']}`, rep3=`{mp['rep3']}` → `{mp['generated'].strip()}`"
            )
        lines.append("")

    lines.append("## 6. Final Verdict: Trigger-Specific Memory vs Shared Style Bias")
    v = metrics["verdict"]
    lines.append(f"### Classification: **{v['classification']}**")
    lines.append(f"- **Summary**: {v['summary']}")
    lines.append(f"- **Multi-Trigger Stability (High-Norm Gate ON)**: {v['multi_trigger_verdict']}")
    lines.append(f"- **4-Write-Prompt Spot Check Finding**: {v['four_write_verdict']}")
    lines.append("")
    for note in v["implications_for_next_phase"]:
        lines.append(f"- {note}")
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t_global = time.perf_counter()
    os.environ["HF_HUB_OFFLINE"] = "1"
    set_all_seeds(SEED)
    device = torch.device("cuda")

    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    vram_log: Dict[str, float] = {}

    with (base_dir / "dataset.json").open("r", encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"[v2.5 Init] Loading {MODEL_ID} in bf16 on {torch.cuda.get_device_name(0)}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    verify_trigger_hit_rates(tokenizer, dataset)
    # Verify 100% key_fact token mapping across all 20 items
    for it in dataset["items"]:
        for pr in it["write_prompts"] + it["eval_prompts"]:
            find_key_token_indices_in_target(tokenizer, pr, it["target_text"], it["key_fact"])
    print("[v2.5 Pre-Flight] 100% Trigger & Key-Token localization verified.")

    engine = SuffixOnlyEngine(model, device)
    d_hidden = int(model.config.hidden_size)
    train_items = [it for it in dataset["items"] if it["split"] == "basis_train"]
    test_items = [it for it in dataset["items"] if it["split"] == "basis_test"]

    # Compute Layer 14 k_ref, ||h[t_trig]||, and gate calibration
    k_refs_by_item: Dict[str, Dict[int, torch.Tensor]] = {}
    h_norms_by_item: Dict[str, Dict[int, float]] = {}
    for it in dataset["items"]:
        iid = it["id"]
        tr = it["trigger_str"]
        k_refs_by_item[iid] = compute_k_ref_for_item(model, tokenizer, it["write_prompts"], tr, LAYERS, device)
        norms = []
        for pr in it["write_prompts"]:
            p_ids, evs = find_trigger_token_positions(tokenizer, pr, [tr])
            caps = capture_layer_hidden_states(model, torch.tensor([p_ids], device=device), LAYERS)
            norms.append(float(caps[LAYER][0, evs[0][0]].float().norm().item()))
        h_norms_by_item[iid] = {LAYER: float(np.mean(norms))}

    gate_cal = calibrate_gate_params(model, tokenizer, dataset, LAYERS, k_refs_by_item, device)[LAYER]
    gate_tau = gate_cal["gate_tau"]
    gate_scale = gate_cal["calibrated_gate_scale"]
    print(
        f"[v2.5 Gate] Layer 14: ||h||={gate_cal['mean_h_norm']:.2f}, gate_tau={gate_tau:.4f}, "
        f"gate_scale={gate_scale:.1f} (write_sim={gate_cal['write_sim']['mean']:.4f}, "
        f"eval_sim={gate_cal['eval_sim']['mean']:.4f}, hard_neg_sim={gate_cal['hard_neg_sim']['mean']:.4f})"
    )

    # Precompute baseline logits for canaries and multi-trigger prompts
    base_canary_logits: Dict[str, torch.Tensor] = {}
    for it in dataset["items"]:
        c_p, c_t, _ = tokenize_prompt_and_target(
            tokenizer, it["hard_negative_canary"]["prompt"], it["hard_negative_canary"]["continuation"], [it["trigger_str"]]
        )
        _, logits = compute_nll_with_hook(model, c_p, c_t, None, [], device)
        base_canary_logits[it["id"]] = logits

    all_trigs = [it["trigger_str"] for it in dataset["items"]]
    base_multi_logits: Dict[str, torch.Tensor] = {}
    for m_it in dataset["multi_trigger_prompts"]:
        m_p, m_t, _ = tokenize_prompt_and_target(tokenizer, m_it["prompt"], m_it["continuation"], all_trigs)
        _, logits = compute_nll_with_hook(model, m_p, m_t, None, [], device)
        base_multi_logits[m_it["id"]] = logits

    # Evaluate BASELINE on basis_test & multi_trigger
    baseline_bt = evaluate_v25_condition(
        model, tokenizer, test_items, [], base_canary_logits, device,
        max_ratio=0.50, use_gate=False, gate_scale=gate_scale, gate_tau=gate_tau, collect_samples=5,
    )
    baseline_multi = evaluate_multi_trigger_v25(
        model, tokenizer, dataset, [], base_multi_logits, device,
        max_ratio=0.50, use_gate=False, gate_scale=gate_scale, gate_tau=gate_tau,
    )
    print(
        f"[Baseline basis_test] write_NLL={baseline_bt['write_nll']:.4f}, eval_NLL={baseline_bt['eval_nll']:.4f}, "
        f"Key_NLL={baseline_bt['eval_key_nll']:.4f}, Key_Top5={baseline_bt['eval_key_top5_acc']*100:.1f}%, "
        f"Substr={baseline_bt['eval_substring_match']*100:.1f}%"
    )
    clear_vram("prep_and_baseline", vram_log)

    # Build sink-free U_act_pca (up to rank 48 for padding r=16 and r=32 cleanly)
    pca_prompts = list(dataset["general_corpus_prompts"])
    for it in dataset["items"]:
        pca_prompts.extend(it["write_prompts"])
    u_pca_48, _ = build_activation_pca_basis(model, tokenizer, pca_prompts, LAYERS, 48, device)

    # Train 10 basis_train Oracle vectors at Layer 14 (max_ratio=0.50, 35 steps) to construct U_recursive
    print("\n[Basis] Optimizing 10 basis_train Oracle vectors at Layer 14 (max_ratio=0.50)...")
    set_all_seeds(SEED)
    train_oracle_deltas: Dict[str, Dict[int, torch.Tensor]] = {}
    for it in train_items:
        iid = it["id"]
        d_it, _ = optimize_oracle_item(
            model, tokenizer, it, LAYERS, k_refs_by_item[iid], h_norms_by_item[iid],
            num_write_prompts=2, device=device, steps=ORACLE_STEPS_V25, max_ratio=0.50,
        )
        train_oracle_deltas[iid] = d_it
    clear_vram("train_oracle_basis", vram_log)

    train_vecs_list = [train_oracle_deltas[it["id"]][LAYER] for it in train_items]
    u_rec_by_rank: Dict[int, Dict[int, torch.Tensor]] = {}
    rec_meta_by_rank: Dict[int, Any] = {}
    for rank in (16, 32):
        u_rec, rmeta = build_recursive_basis(
            {LAYER: train_vecs_list}, rank=rank, device=device,
            fallback_basis_by_layer=u_pca_48, unit_normalize=True,
        )
        u_rec_by_rank[rank] = u_rec
        rec_meta_by_rank[rank] = rmeta[LAYER]
        print(f"  Built U_recursive (r={rank}): svd_used={rmeta[LAYER]['svd_effective_rank_used']}, padded={rmeta[LAYER]['padded_cols']}, top3_sv={[round(x,3) for x in rmeta[LAYER]['singular_values'][:3]]}")

    # ==================== 1. HIGH-NORM CAUSAL CONTROL MATRIX ====================
    print("\n=== 1. High-Norm Causal Control Matrix (Layer 14, basis_test 10 items) ===")
    causal_matrix: Dict[str, Any] = {}
    zo_test_deltas_store: Dict[str, Dict[str, Dict[int, torch.Tensor]]] = {}

    for max_ratio in (0.50, 0.75):
        for rank in (16, 32):
            cfg_key = f"ratio{max_ratio:.2f}_r{rank}"
            set_all_seeds(SEED)
            deltas_bt, curves_bt, times_bt = run_zo_condition(
                engine, tokenizer, test_items, LAYERS, k_refs_by_item, u_rec_by_rank[rank],
                steps=ZO_STEPS, batch_size=ZO_BATCH_SIZE, max_ratio=max_ratio,
            )
            zo_test_deltas_store[cfg_key] = deltas_bt
            sec_slot = float(np.mean(times_bt))

            zo_slots = build_slot_bank({"items": test_items}, LAYERS, k_refs_by_item, deltas_bt)
            shuf_slots = make_shuffled_slots(test_items, k_refs_by_item, deltas_bt, seed=SEED + 2000)
            rdir_slots = make_random_dir_slots(test_items, k_refs_by_item, deltas_bt, d_hidden, seed=SEED + 1000, device=device)

            ev_zo_off = evaluate_v25_condition(
                model, tokenizer, test_items, zo_slots, base_canary_logits, device,
                max_ratio=max_ratio, use_gate=False, gate_scale=gate_scale, gate_tau=gate_tau, collect_samples=5,
            )
            ev_zo_on = evaluate_v25_condition(
                model, tokenizer, test_items, zo_slots, base_canary_logits, device,
                max_ratio=max_ratio, use_gate=True, gate_scale=gate_scale, gate_tau=gate_tau, collect_samples=5,
            )
            ev_shuf_off = evaluate_v25_condition(
                model, tokenizer, test_items, shuf_slots, base_canary_logits, device,
                max_ratio=max_ratio, use_gate=False, gate_scale=gate_scale, gate_tau=gate_tau, collect_samples=5,
            )
            ev_shuf_on = evaluate_v25_condition(
                model, tokenizer, test_items, shuf_slots, base_canary_logits, device,
                max_ratio=max_ratio, use_gate=True, gate_scale=gate_scale, gate_tau=gate_tau, collect_samples=3,
            )
            ev_rdir = evaluate_v25_condition(
                model, tokenizer, test_items, rdir_slots, base_canary_logits, device,
                max_ratio=max_ratio, use_gate=False, gate_scale=gate_scale, gate_tau=gate_tau, collect_samples=3,
            )

            # Causal Decomposition: Total Gain = Style Bias + Trigger-Specific Gain
            eval_total = baseline_bt["eval_nll"] - ev_zo_off["eval_nll"]
            eval_style = baseline_bt["eval_nll"] - ev_shuf_off["eval_nll"]
            eval_spec = ev_shuf_off["eval_nll"] - ev_zo_off["eval_nll"]
            key_total = baseline_bt["eval_key_nll"] - ev_zo_off["eval_key_nll"]
            key_style = baseline_bt["eval_key_nll"] - ev_shuf_off["eval_key_nll"]
            key_spec = ev_shuf_off["eval_key_nll"] - ev_zo_off["eval_key_nll"]
            kl_red = 100.0 * (ev_zo_off["hard_neg_kl"] - ev_zo_on["hard_neg_kl"]) / max(ev_zo_off["hard_neg_kl"], 1e-9)

            causal_matrix[cfg_key] = {
                "max_ratio": max_ratio,
                "rank": rank,
                "sec_per_slot": sec_slot,
                "mean_write_curve": np.mean(np.array(curves_bt), axis=0).tolist(),
                "ZO_U_recursive_GATE_OFF": ev_zo_off,
                "ZO_U_recursive_GATE_ON": ev_zo_on,
                "SHUFFLED_HASH_GATE_OFF": ev_shuf_off,
                "SHUFFLED_HASH_GATE_ON": ev_shuf_on,
                "RANDOM_DIR": ev_rdir,
                "causal_decomposition": {
                    "eval_total_gain": eval_total,
                    "eval_style_bias": eval_style,
                    "eval_specific_gain": eval_spec,
                    "eval_style_share_pct": (100.0 * eval_style / eval_total) if abs(eval_total) > 1e-5 else 0.0,
                    "eval_specific_share_pct": (100.0 * eval_spec / eval_total) if abs(eval_total) > 1e-5 else 0.0,
                    "key_total_gain": key_total,
                    "key_style_bias": key_style,
                    "key_specific_gain": key_spec,
                    "hardneg_kl_reduction_pct": kl_red,
                },
            }
            print(
                f"  [{cfg_key}] ({sec_slot:.2f}s/slot) | "
                f"ZO_OFF: eval={ev_zo_off['eval_nll']:.3f}, Key={ev_zo_off['eval_key_nll']:.3f}, Top5={ev_zo_off['eval_key_top5_acc']*100:.1f}%, Sub={ev_zo_off['eval_substring_match']*100:.1f}% | "
                f"SHUF_OFF: eval={ev_shuf_off['eval_nll']:.3f}, Key={ev_shuf_off['eval_key_nll']:.3f}, Top5={ev_shuf_off['eval_key_top5_acc']*100:.1f}% | "
                f"RDIR: eval={ev_rdir['eval_nll']:.3f}, Key={ev_rdir['eval_key_nll']:.3f} | "
                f"Style={eval_style:+.3f} vs Spec={eval_spec:+.3f} (Key Spec={key_spec:+.3f}) | HardNeg KL -{kl_red:.1f}%"
            )
            clear_vram(f"causal_{cfg_key}", vram_log)

    # ==================== 2. FOUR-WRITE-PROMPT SPOT CHECK ====================
    print("\n=== 2. Four-Write-Prompt Spot Check (item_11 & item_14, 2-write vs 4-write) ===")
    spot_ids = ["item_11", "item_14"]
    spot_items_2w = [it for it in test_items if it["id"] in spot_ids]
    spot_items_4w = []
    for it in spot_items_2w:
        it4 = dict(it)
        it4["write_prompts"] = list(it["write_prompts"]) + list(EXTRA_WRITE_PROMPTS[it["id"]])
        spot_items_4w.append(it4)

    # Recompute k_ref on 4 write prompts for spot items
    k_refs_4w = dict(k_refs_by_item)
    for it4 in spot_items_4w:
        k_refs_4w[it4["id"]] = compute_k_ref_for_item(model, tokenizer, it4["write_prompts"], it4["trigger_str"], LAYERS, device)

    four_write_rows: List[Dict[str, Any]] = []
    for max_ratio in (0.50, 0.75):
        for n_w, s_items, kr_map in ((2, spot_items_2w, k_refs_by_item), (4, spot_items_4w, k_refs_4w)):
            # Oracle Backprop
            set_all_seeds(SEED)
            d_ora: Dict[str, Dict[int, torch.Tensor]] = {}
            for it in s_items:
                d_it, _ = optimize_oracle_item(
                    model, tokenizer, it, LAYERS, kr_map[it["id"]], h_norms_by_item[it["id"]],
                    num_write_prompts=n_w, device=device, steps=ORACLE_STEPS_V25, max_ratio=max_ratio,
                )
                d_ora[it["id"]] = d_it
            sl_ora = build_slot_bank({"items": s_items}, LAYERS, kr_map, d_ora)
            ev_ora = evaluate_v25_condition(
                model, tokenizer, s_items, sl_ora, base_canary_logits, device,
                max_ratio=max_ratio, use_gate=False, gate_scale=gate_scale, gate_tau=gate_tau,
                collect_samples=2, eval_canaries=False,
            )
            four_write_rows.append(
                {
                    "method": "Oracle_L14",
                    "max_ratio": max_ratio,
                    "num_write_prompts": n_w,
                    **ev_ora,
                }
            )
            print(
                f"  Oracle  ratio={max_ratio:.2f} {n_w}w: write={ev_ora['write_nll']:.3f}, eval={ev_ora['eval_nll']:.3f}, "
                f"Key={ev_ora['eval_key_nll']:.3f}, Top5={ev_ora['eval_key_top5_acc']*100:.1f}%, Substr={ev_ora['eval_substring_match']*100:.1f}%"
            )

            # ZO_U_recursive (r=16)
            set_all_seeds(SEED)
            d_zo, _, _ = run_zo_condition(
                engine, tokenizer, s_items, LAYERS, kr_map, u_rec_by_rank[16],
                steps=ZO_STEPS, batch_size=ZO_BATCH_SIZE, max_ratio=max_ratio,
            )
            sl_zo = build_slot_bank({"items": s_items}, LAYERS, kr_map, d_zo)
            ev_zo = evaluate_v25_condition(
                model, tokenizer, s_items, sl_zo, base_canary_logits, device,
                max_ratio=max_ratio, use_gate=False, gate_scale=gate_scale, gate_tau=gate_tau,
                collect_samples=2, eval_canaries=False,
            )
            four_write_rows.append(
                {
                    "method": "ZO_U_recursive_r16",
                    "max_ratio": max_ratio,
                    "num_write_prompts": n_w,
                    **ev_zo,
                }
            )
            print(
                f"  ZO_r16  ratio={max_ratio:.2f} {n_w}w: write={ev_zo['write_nll']:.3f}, eval={ev_zo['eval_nll']:.3f}, "
                f"Key={ev_zo['eval_key_nll']:.3f}, Top5={ev_zo['eval_key_top5_acc']*100:.1f}%, Substr={ev_zo['eval_substring_match']*100:.1f}%"
            )
    clear_vram("four_write_spot_check", vram_log)

    # ==================== 3. HIGH-NORM MULTI-TRIGGER INTERFERENCE ====================
    print("\n=== 3. High-Norm Multi-Trigger Interference Check (All 20 ZO Slots Active) ===")
    multi_results: Dict[str, Any] = {"BASELINE": baseline_multi}
    for max_ratio in (0.50, 0.75):
        # Train basis_train 10 items with leave-one-out U_recursive (r=16) so ALL 20 slots are genuine ZO slots
        set_all_seeds(SEED)
        full20_deltas: Dict[str, Dict[int, torch.Tensor]] = dict(zo_test_deltas_store[f"ratio{max_ratio:.2f}_r16"])
        for idx_tr, it in enumerate(train_items):
            loo_vecs = [train_oracle_deltas[other["id"]][LAYER] for j, other in enumerate(train_items) if j != idx_tr]
            u_loo, _ = build_recursive_basis(
                {LAYER: loo_vecs}, rank=16, device=device, fallback_basis_by_layer=u_pca_48, unit_normalize=True
            )
            d_tr, _, _ = run_zo_condition(
                engine, tokenizer, [it], LAYERS, k_refs_by_item, u_loo,
                steps=ZO_STEPS, batch_size=ZO_BATCH_SIZE, max_ratio=max_ratio,
            )
            full20_deltas[it["id"]] = d_tr[it["id"]]

        slots_20 = build_slot_bank(dataset, LAYERS, k_refs_by_item, full20_deltas)
        for use_g, g_tag in ((True, "GATE_ON"), (False, "GATE_OFF")):
            mkey = f"ratio{max_ratio:.2f}_{g_tag}"
            mres = evaluate_multi_trigger_v25(
                model, tokenizer, dataset, slots_20, base_multi_logits, device,
                max_ratio=max_ratio, use_gate=use_g, gate_scale=gate_scale, gate_tau=gate_tau,
            )
            multi_results[mkey] = mres
            print(
                f"  [{mkey}] mean_NLL={mres['mean_nll']:.4f}, mean_KL={mres['mean_kl']:.5f} (max={mres['max_kl']:.5f}), "
                f"mean_rep3={mres['mean_rep3']:.4f} (max={mres['max_rep3']:.4f}), mean_gate={mres['mean_gate']:.4f}"
            )
    clear_vram("multi_trigger_high_norm", vram_log)

    # ==================== VERDICT SYNTHESIS ====================
    d50 = causal_matrix["ratio0.50_r16"]["causal_decomposition"]
    d75 = causal_matrix["ratio0.75_r16"]["causal_decomposition"]
    d50_32 = causal_matrix["ratio0.50_r32"]["causal_decomposition"]
    d75_32 = causal_matrix["ratio0.75_r32"]["causal_decomposition"]

    avg_spec_share = float(
        np.mean([d["eval_specific_share_pct"] for d in (d50, d75, d50_32, d75_32)])
    )
    avg_key_spec = float(
        np.mean([d["key_specific_gain"] for d in (d50, d75, d50_32, d75_32)])
    )
    max_key_spec = max(d["key_specific_gain"] for d in (d50, d75, d50_32, d75_32))

    if avg_spec_share >= 60.0 and avg_key_spec >= 0.25:
        classification = "TRIGGER-SPECIFIC MEMORY CONFIRMED"
        summary = (
            f"ZO_U_recursive strongly outperforms SHUFFLED_HASH on both full Eval NLL "
            f"(specific share avg {avg_spec_share:.1f}%) and unique Key-Token NLL (avg specific gain {avg_key_spec:+.4f}, max {max_key_spec:+.4f})."
        )
    elif avg_spec_share >= 25.0 or max_key_spec >= 0.15:
        classification = "MIXED (SHARED STYLE BIAS + PARTIAL TRIGGER-SPECIFIC MEMORY)"
        summary = (
            f"A substantial share of the Eval NLL reduction comes from shared domain/style bias "
            f"(SHUFFLED_HASH also lowers Eval NLL: ratio0.50_r16 style={d50['eval_style_bias']:+.4f} vs specific={d50['eval_specific_gain']:+.4f}; "
            f"ratio0.75_r16 style={d75['eval_style_bias']:+.4f} vs specific={d75['eval_specific_gain']:+.4f}), "
            f"with partial trigger-specific signal on Key_NLL (r16: {d50['key_specific_gain']:+.4f} / {d75['key_specific_gain']:+.4f}, "
            f"r32: {d50_32['key_specific_gain']:+.4f} / {d75_32['key_specific_gain']:+.4f})."
        )
    else:
        classification = "DOMINATED BY SHARED DOMAIN/STYLE BIAS (NOT TRIGGER-SPECIFIC MEMORY)"
        summary = (
            f"SHUFFLED_HASH achieves nearly the same (or better) Eval NLL and Key_NLL reduction as ZO_U_recursive "
            f"(ratio0.50_r16 style={d50['eval_style_bias']:+.4f} vs specific={d50['eval_specific_gain']:+.4f}; "
            f"Key specific={d50['key_specific_gain']:+.4f} at 0.50, {d75['key_specific_gain']:+.4f} at 0.75). "
            f"Thus the -0.57 NLL drop in U_recursive is predominantly a shared technical-domain style prior rather than trigger-specific factual recall."
        )

    m50_on = multi_results["ratio0.50_GATE_ON"]
    m75_on = multi_results["ratio0.75_GATE_ON"]
    m_base = multi_results["BASELINE"]
    if m50_on["max_rep3"] <= 0.30 and m75_on["max_rep3"] <= 0.35 and m75_on["mean_kl"] < 0.15:
        mt_verdict = (
            f"STABLE — Gate ON keeps Multi-Trigger interference low (0.50: KL={m50_on['mean_kl']:.5f}, rep3={m50_on['mean_rep3']:.3f}; "
            f"0.75: KL={m75_on['mean_kl']:.5f}, rep3={m75_on['mean_rep3']:.3f} vs baseline rep3={m_base['mean_rep3']:.3f}) with coherent continuations."
        )
    else:
        mt_verdict = (
            f"DEGRADED — High-norm multi-trigger caused elevated KL/repetition "
            f"(0.50: KL={m50_on['mean_kl']:.5f}, max_rep3={m50_on['max_rep3']:.3f}; "
            f"0.75: KL={m75_on['mean_kl']:.5f}, max_rep3={m75_on['max_rep3']:.3f})."
        )

    ora_2w_75 = next(r for r in four_write_rows if r["method"] == "Oracle_L14" and r["max_ratio"] == 0.75 and r["num_write_prompts"] == 2)
    ora_4w_75 = next(r for r in four_write_rows if r["method"] == "Oracle_L14" and r["max_ratio"] == 0.75 and r["num_write_prompts"] == 4)
    zo_2w_75 = next(r for r in four_write_rows if r["method"] == "ZO_U_recursive_r16" and r["max_ratio"] == 0.75 and r["num_write_prompts"] == 2)
    zo_4w_75 = next(r for r in four_write_rows if r["method"] == "ZO_U_recursive_r16" and r["max_ratio"] == 0.75 and r["num_write_prompts"] == 4)
    fw_verdict = (
        f"At max_ratio=0.75, 4-write vs 2-write changed Oracle Eval NLL {ora_2w_75['eval_nll']:.3f}->{ora_4w_75['eval_nll']:.3f} "
        f"(Key_NLL {ora_2w_75['eval_key_nll']:.3f}->{ora_4w_75['eval_key_nll']:.3f}, Substr {ora_2w_75['eval_substring_match']*100:.1f}%->{ora_4w_75['eval_substring_match']*100:.1f}%) "
        f"and ZO_r16 Eval NLL {zo_2w_75['eval_nll']:.3f}->{zo_4w_75['eval_nll']:.3f} "
        f"(Key_NLL {zo_2w_75['eval_key_nll']:.3f}->{zo_4w_75['eval_key_nll']:.3f}, Substr {zo_2w_75['eval_substring_match']*100:.1f}%->{zo_4w_75['eval_substring_match']*100:.1f}%)."
    )

    implications = [
        "If style bias dominates SHUFFLED_HASH, centering U_recursive (removing the mean technical-style direction PC1 before SVD) or optimizing on contrastive/key-weighted loss is required before advancing to forgetting/distillation.",
        "If Key_NLL improves strongly under Oracle 4-write (full-rank d=2048) while r=16/32 ZO lags on Key_NLL, the remaining bottleneck is subspace dimensionality for orthogonal arbitrary numerals/identifiers rather than the Delta-Engram injection mechanism itself.",
    ]

    peak_gb = max(vram_log.values()) if vram_log else 0.0
    assert peak_gb < VRAM_LIMIT_GB, f"Peak VRAM {peak_gb:.2f} GB exceeded {VRAM_LIMIT_GB} GB!"
    elapsed_total = time.perf_counter() - t_global

    metrics = {
        "config": {
            "model_id": MODEL_ID,
            "layer": LAYER,
            "seed": SEED,
            "gate_tau": gate_tau,
            "gate_scale": gate_scale,
            "mean_h_norm": gate_cal["mean_h_norm"],
            "zo_steps": ZO_STEPS,
            "zo_batch_size": ZO_BATCH_SIZE,
            "oracle_steps": ORACLE_STEPS_V25,
            "ranks_tested": [16, 32],
            "max_ratios_tested": [0.50, 0.75],
        },
        "basis_meta": {str(k): v for k, v in rec_meta_by_rank.items()},
        "baseline_basis_test": baseline_bt,
        "causal_matrix": causal_matrix,
        "four_write_spot_check": four_write_rows,
        "multi_trigger": multi_results,
        "vram_by_phase_gb": vram_log,
        "peak_vram_overall_gb": peak_gb,
        "elapsed_total_sec": elapsed_total,
        "verdict": {
            "classification": classification,
            "summary": summary,
            "multi_trigger_verdict": mt_verdict,
            "four_write_verdict": fw_verdict,
            "implications_for_next_phase": implications,
        },
    }

    m_path = results_dir / "metrics_v2_5.json"
    with m_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    r_path = results_dir / "report_v2_5.md"
    render_report_v25(metrics, r_path)

    print("\n================ v2.5 FINAL VERDICT ================")
    print(f"Classification: {classification}")
    print(f"Summary: {summary}")
    print(f"Multi-Trigger: {mt_verdict}")
    print(f"4-Write Spot: {fw_verdict}")
    print(f"Elapsed: {elapsed_total:.1f}s | Peak VRAM: {peak_gb:.2f} GB")
    print(f"Saved: {m_path}")
    print(f"Saved: {r_path}")


if __name__ == "__main__":
    main()
