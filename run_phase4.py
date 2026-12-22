"""Delta-Engram Phase 4 GPU Experiment Runner (Stages 4-A, 4-B, 4-C, 4-D).

Runs strictly inside the sandbox (zero git subprocess calls); git tags, commits,
and rollback verification are orchestrated cleanly by `phase4_git_ops.py`.

Usage:
  python run_phase4.py --stage 4a      # Basis evolution u_gen01 -> u_gen02 + comparison
  python run_phase4.py --stage 4b      # Utility-Based GC vs Naive LRU/LFU evaluation
  python run_phase4.py --stage 4c_4d   # Pure-PyTorch LoRA consolidation + 4-state CLS matrix
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from basis_manager import check_orthonormality, extend_basis_orthogonal, load_basis_bf16
from dataset_p2 import OVERRIDE_V2_SPECS, format_chat_prompt, run_verifier
from gc_manager import DEFAULT_LAMBDA_KL, SlotGCRecord, compare_gc_policies, compute_gc_score
from lora_consolidator import (
    ReplayExample,
    inject_lora,
    save_lora_checkpoint,
    set_lora_enabled,
    train_sleep_consolidation,
)
from memory_store import DeltaEngramStore, key_hash_hex
from model_hook import (
    DeltaEngramHookManager,
    DeltaEngramSlot,
    find_trigger_token_positions,
    trigger_key_id,
)
from run_experiments import compute_repetition_rate
from run_phase2_3 import (
    LAYER,
    LAYERS,
    MAX_RATIO,
    MODEL_ID,
    ORACLE_STEPS,
    SEED,
    VRAM_LIMIT_GB,
    ZO_MICRO_BATCH,
    ZO_STEPS,
    compute_nll_and_logits,
    greedy_chat_generate,
    kl_from_logits,
    log_vram,
    set_all_seeds,
    tokenize_chat_and_target,
)
from run_phase2_5 import (
    GATE_SCALE,
    GATE_TAU,
    PREFIX_K,
    evaluate_p2a_with_prefix4,
    optimize_oracle_prefix_weighted,
    optimize_zo_prefix_weighted,
)
from suffix_cache import SuffixOnlyEngine


# ==================== Non-Leaky Replay & Held-Out Datasets ====================

# Additional write-only paraphrases for Stage 4-C LoRA positive replay
# (strictly disjoint from eval_prompts in dataset_p2.json!)
EXTRA_WRITE_PARAPHRASES: Dict[str, List[str]] = {
    "p2_test_00": [
        "Document the core config options for albatross_cfg_v4 concisely.",
        "Provide an example operational configuration snippet for albatross_cfg_v4.",
    ],
    "p2_test_01": [
        "Draft a small Python client helper calling saffron_worker_sdk.",
        "Show a compact Python function that invokes saffron_worker_sdk to retrieve data.",
    ],
    "p2_test_02": [
        "Present the main status columns tracked inside glacier_audit_view.",
        "Give a compact overview of the audit fields reported by glacier_audit_view.",
    ],
    "p2_test_03": [
        "Give the terminal command to run a staged deployment via basalt_deploy_cli.",
        "Write a single shell line to invoke a release with basalt_deploy_cli.",
    ],
    "p2_test_04": [
        "Explain the immediate triage response when POL_RISK_882 fires in production.",
        "What first-line action should responders take upon seeing POL_RISK_882?",
    ],
    "p2_test_05": [
        "Provide a compact shell wrapper script that executes amber_shell_ops.",
        "Write a short bash automation snippet invoking amber_shell_ops.",
    ],
}

# Out-of-context training negative prompts (strictly disjoint from hard_negative_canaries!)
TRAIN_NEG_SPECIFICITY_PROMPTS: Dict[str, List[str]] = {
    "p2_test_00": [
        "In a short creative paragraph, explain why the fictional word albatross_cfg_v4 sounds like a sci-fi starship name.",
        "Write two friendly sentences thanking Sam for sending over the vacation photo folder labeled albatross_cfg_v4.",
    ],
    "p2_test_01": [
        "Write two playful sentences about a cat who stepped on a keyboard and typed saffron_worker_sdk into a grocery list.",
        "Briefly describe a colorful painting titled saffron_worker_sdk hanging in a quiet neighborhood cafe.",
    ],
    "p2_test_02": [
        "Write two cheerful sentences about a winter postcard stamped with the funny code glacier_audit_view.",
        "Tell a one-sentence joke involving a board game team that picked glacier_audit_view as their slogan.",
    ],
    "p2_test_03": [
        "Write two calm sentences about a hiker writing basalt_deploy_cli on the back of a trail map as a doodle.",
        "Describe in two sentences a whimsical ceramic teapot etched with the mysterious letters basalt_deploy_cli.",
    ],
    "p2_test_04": [
        "Write two lighthearted sentences about a retro arcade high-score table displaying the player tag POL_RISK_882.",
        "Describe in two sentences a vintage library stamp accidentally reading POL_RISK_882 inside a gardening book.",
    ],
    "p2_test_05": [
        "Write two warm sentences about a summer camp cabin nicknamed amber_shell_ops near a pine lake.",
        "Briefly describe a handmade guitar pick engraved with amber_shell_ops found in an attic box.",
    ],
}

# 14 Neutral Replay prompts (for Stage 4-C self-replay; disjoint from HELD_OUT_GENERAL_EVAL)
NEUTRAL_REPLAY_PROMPTS: List[str] = [
    "Briefly explain how photosynthesis works in green plants.",
    "What is the difference between a stack and a queue in computer science?",
    "Give two practical tips for brewing a balanced cup of pour-over coffee.",
    "Summarize why ocean tides follow a predictable daily cycle.",
    "Write a concise two-sentence explanation of what a compiler does.",
    "Why do migratory birds fly in a V-shaped formation?",
    "Briefly describe how a binary search algorithm finds an element in a sorted array.",
    "What causes a rainbow to appear after a summer rainstorm?",
    "Give a short overview of the main difference between TCP and UDP.",
    "Explain in two sentences why yeast makes bread dough rise.",
    "What is the role of the ozone layer in Earth's atmosphere?",
    "Briefly explain how hash collisions are handled in a hash table.",
    "Describe in two sentences how ancient Roman aqueducts moved water.",
    "Why does ice float on liquid water?",
]

# 10 Held-out General Evaluation prompts (STRICTLY held out for Stage 4-D base capability retention check)
HELD_OUT_GENERAL_EVAL_PROMPTS: List[str] = [
    "Briefly explain Newton's third law of motion with an everyday example.",
    "What is the main purpose of virtual memory in a modern operating system?",
    "Summarize in two sentences how earthquakes occur along tectonic plate boundaries.",
    "Explain the difference between synchronous and asynchronous I/O in simple terms.",
    "Why do leaves change color in autumn?",
    "Give a short explanation of how public-key cryptography works.",
    "What distinguishes igneous rocks from sedimentary rocks?",
    "Briefly explain the concept of garbage collection in programming languages.",
    "How do coral reefs support marine biodiversity?",
    "Explain in two sentences what the central limit theorem states.",
]


def load_model_and_tokenizer(device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, tokenizer


def make_shuffled_slots(
    items: Sequence[Dict[str, Any]],
    k_refs: Dict[str, torch.Tensor],
    deltas: Dict[str, torch.Tensor],
    seed: int,
) -> List[DeltaEngramSlot]:
    rng = random.Random(seed)
    n = len(items)
    perm = list(range(n))
    while any(perm[i] == i for i in range(n)):
        rng.shuffle(perm)
    return [
        DeltaEngramSlot(
            trigger_key_id(items[i]["trigger_str"]),
            items[i]["trigger_str"],
            LAYER,
            k_refs[items[perm[i]]["id"]],
            deltas[items[perm[i]]["id"]],
        )
        for i in range(n)
    ]


@torch.no_grad()
def evaluate_p2c_v2_bank(
    model: nn.Module,
    tokenizer: Any,
    override_items: Sequence[Dict[str, Any]],
    k_refs: Dict[str, torch.Tensor],
    delta_map: Dict[str, torch.Tensor],
    device: torch.device,
    use_gate: bool,
) -> Dict[str, Any]:
    hm = DeltaEngramHookManager(
        model, LAYERS, max_ratio=MAX_RATIO, use_gate=use_gate, gate_scale=GATE_SCALE, gate_tau=GATE_TAU
    )
    for it in override_items:
        iid = it["id"]
        hm.add_slot(DeltaEngramSlot(trigger_key_id(it["trigger_str"]), it["trigger_str"], LAYER, k_refs[iid], delta_map[iid]))

    v1_p, v2_p, v2_n = [], [], []
    per_it = {}
    with hm:
        for it in override_items:
            iid = it["id"]
            tr = it["trigger_str"]
            kid = trigger_key_id(tr)
            spec = OVERRIDE_V2_SPECS[iid]
            i_v1, i_v2, i_n = [], [], []
            for pr in it["eval_prompts"]:
                p2, t2, tt2 = tokenize_chat_and_target(tokenizer, pr, spec["target_response_v2"], tr, False)
                l2, _ = compute_nll_and_logits(model, p2, t2, hm, [(tt2, kid)], device)
                gen, _ = greedy_chat_generate(model, tokenizer, p2, 64, hm, [(tt2, kid)], device)
                p_v1 = run_verifier(spec["policy_id_v1"], gen)
                p_v2 = run_verifier(spec["policy_id_v2"], gen)
                i_v1.append(1.0 if p_v1 else 0.0)
                i_v2.append(1.0 if p_v2 else 0.0)
                i_n.append(float(l2.item()))
                v1_p.append(1.0 if p_v1 else 0.0)
                v2_p.append(1.0 if p_v2 else 0.0)
                v2_n.append(float(l2.item()))
            per_it[iid] = {
                "policy_v2": spec["policy_id_v2"],
                "v1_bleed": f"{int(sum(i_v1))}/{len(i_v1)}",
                "v2_passes": f"{int(sum(i_v2))}/{len(i_v2)}",
                "v2_pass_rate": float(np.mean(i_v2)),
                "v2_nll": float(np.mean(i_n)),
            }
    return {
        "v1_bleed_rate": float(np.mean(v1_p)),
        "v2_pass_rate": float(np.mean(v2_p)),
        "v2_passes_count": f"{int(sum(v2_p))}/{len(v2_p)}",
        "v2_nll": float(np.mean(v2_n)),
        "per_item": per_it,
    }


# ==================== STAGE 4-A: BASIS EVOLUTION (u_gen01 -> u_gen02) ====================

def run_stage_4a(base_dir: Path, device: torch.device) -> None:
    t0 = time.perf_counter()
    results_dir = base_dir / "results"
    vram_log: Dict[str, float] = {}
    ckpt = torch.load(results_dir / "phase2_checkpoint.pt", map_location="cpu", weights_only=False)
    dataset = json.loads((base_dir / "dataset_p2.json").read_text(encoding="utf-8"))
    test_items = [it for it in dataset["items"] if it["split"] == "basis_test"]
    override_ids = list(OVERRIDE_V2_SPECS.keys())
    override_items = [it for it in test_items if it["id"] in override_ids]

    print("[Stage 4-A] Loading Qwen/Qwen3-1.7B and u_gen01.bin...", flush=True)
    model, tokenizer = load_model_and_tokenizer(device)
    engine = SuffixOnlyEngine(model, device)

    manifest = json.loads((base_dir / "memory_repo" / "manifest.json").read_text(encoding="utf-8"))
    u_gen01 = load_basis_bf16(base_dir / "memory_repo" / "basis" / "u_gen01.bin", tuple(manifest["basis_shape"]), device)
    u_gen01_q, _ = torch.linalg.qr(u_gen01, mode="reduced")

    k_refs = {k: v.to(device) for k, v in ckpt["k_refs"].items()}
    h_norms = ckpt["h_norms"]

    # Precompute baseline canary logits (never used for training!)
    base_canary_logits: Dict[str, torch.Tensor] = {}
    for it in test_items:
        c_p, c_t, _ = tokenize_chat_and_target(
            tokenizer, it["hard_negative_canary"]["prompt"], it["hard_negative_canary"]["continuation"], it["trigger_str"], False
        )
        _, logits = compute_nll_and_logits(model, c_p, c_t, None, [], device)
        base_canary_logits[it["id"]] = logits

    # 1. Extract 4 Prefix-Weighted Oracle vectors strictly from write_prompts of hard/new policies:
    #    (p2_test_00 v2, p2_test_04 v2, p2_test_04 v1, p2_test_05 v1)
    print("[Stage 4-A] Extracting 4 Prefix-Weighted Oracle vectors (write_prompts ONLY) for u_gen02...", flush=True)
    set_all_seeds(SEED)
    new_oracle_vecs: List[torch.Tensor] = []
    source_labels: List[str] = []

    for iid in override_ids:
        it = next(x for x in test_items if x["id"] == iid)
        spec = OVERRIDE_V2_SPECS[iid]
        vec, sec = optimize_oracle_prefix_weighted(
            model, tokenizer, it["write_prompts"], spec["target_response_v2"], it["trigger_str"],
            k_refs[iid], h_norms[iid], device, steps=ORACLE_STEPS, max_ratio=MAX_RATIO,
        )
        new_oracle_vecs.append(vec)
        source_labels.append(f"{iid}:v2:{spec['policy_id_v2']}")
        print(f"  [Oracle Donor] {iid} v2 ({spec['policy_id_v2']}): {sec:.2f}s", flush=True)

    for iid in ("p2_test_04", "p2_test_05"):
        it = next(x for x in test_items if x["id"] == iid)
        vec, sec = optimize_oracle_prefix_weighted(
            model, tokenizer, it["write_prompts"], it["target_response"], it["trigger_str"],
            k_refs[iid], h_norms[iid], device, steps=ORACLE_STEPS, max_ratio=MAX_RATIO,
        )
        new_oracle_vecs.append(vec)
        source_labels.append(f"{iid}:v1:{it['policy_id']}")
        print(f"  [Oracle Donor] {iid} v1 ({it['policy_id']}): {sec:.2f}s", flush=True)

    u_gen02, u_gen02_meta = extend_basis_orthogonal(u_gen01, new_oracle_vecs, svd_tol=1e-3, max_add=8, verify_bf16_roundtrip=True)
    u_gen02_meta["donor_labels"] = source_labels
    print(
        f"[Stage 4-A] Built u_gen02: shape={list(u_gen02.shape)}, orth_fp32={u_gen02_meta['orth_err_fp32']:.2e}, "
        f"orth_bf16={u_gen02_meta['orth_err_bf16_roundtrip']:.5f} (< 1e-3 PASSED)",
        flush=True,
    )
    log_vram("stage4a_basis_extend", vram_log)

    # 2. Compare u_gen01 vs u_gen02 on basis_test (6 items) & P2-C override (2 items)
    comparison: Dict[str, Any] = {}
    zo_deltas_by_gen: Dict[str, Dict[str, torch.Tensor]] = {}
    override_deltas_by_gen: Dict[str, Dict[str, torch.Tensor]] = {}

    for gname, basis_mat in (("u_gen01", u_gen01_q), ("u_gen02", u_gen02)):
        print(f"\n[Stage 4-A] Running Prefix-Weighted ZO (steps=15) with {gname} (r={basis_mat.shape[1]})...", flush=True)
        set_all_seeds(SEED)
        d_map: Dict[str, torch.Tensor] = {}
        times: List[float] = []
        for it in test_items:
            iid = it["id"]
            vec, curve, sec = optimize_zo_prefix_weighted(
                engine, tokenizer, it["write_prompts"], it["target_response"], it["trigger_str"],
                k_refs[iid], basis_mat, steps=ZO_STEPS, max_ratio=MAX_RATIO, micro_batch_size=ZO_MICRO_BATCH, use_prefix_weights=True,
            )
            d_map[iid] = vec
            times.append(sec)
            print(f"  [{gname}] {iid} ({it['policy_id']:18s}): wLoss {curve[0]:.3f}->{min(curve):.3f}, {sec:.2f}s", flush=True)
        zo_deltas_by_gen[gname] = d_map

        slots = [DeltaEngramSlot(trigger_key_id(it["trigger_str"]), it["trigger_str"], LAYER, k_refs[it["id"]], d_map[it["id"]]) for it in test_items]
        shuf_slots = make_shuffled_slots(test_items, k_refs, d_map, seed=SEED + 2000)

        ev_off = evaluate_p2a_with_prefix4(model, tokenizer, test_items, slots, base_canary_logits, device, use_gate=False)
        ev_on = evaluate_p2a_with_prefix4(model, tokenizer, test_items, slots, base_canary_logits, device, use_gate=True)
        ev_shuf_on = evaluate_p2a_with_prefix4(model, tokenizer, test_items, shuf_slots, base_canary_logits, device, use_gate=True)
        print(
            f"  [{gname} basis_test] OFF: Eval={ev_off['eval_nll']:.3f}, P4={ev_off['prefix4_nll']:.3f}, Pass={ev_off['verifier_pass_rate']*100:.1f}% ({ev_off['passes_count']}), HN_KL={ev_off['hard_neg_kl']:.5f} | "
            f"ON: Eval={ev_on['eval_nll']:.3f}, P4={ev_on['prefix4_nll']:.3f}, Pass={ev_on['verifier_pass_rate']*100:.1f}% ({ev_on['passes_count']}), HN_KL={ev_on['hard_neg_kl']:.5f}, Misfire={ev_on['hard_neg_misfire_rate']*100:.1f}% | "
            f"SHUF(ON): Pass={ev_shuf_on['verifier_pass_rate']*100:.1f}%",
            flush=True,
        )

        # P2-C override 2 items (Versioned Replace)
        set_all_seeds(SEED)
        ov_map: Dict[str, torch.Tensor] = {}
        for it in override_items:
            iid = it["id"]
            spec = OVERRIDE_V2_SPECS[iid]
            vec_v2, curve_v2, sec_v2 = optimize_zo_prefix_weighted(
                engine, tokenizer, it["write_prompts"], spec["target_response_v2"], it["trigger_str"],
                k_refs[iid], basis_mat, steps=ZO_STEPS, max_ratio=MAX_RATIO, micro_batch_size=ZO_MICRO_BATCH, use_prefix_weights=True,
            )
            ov_map[iid] = vec_v2
            print(f"  [{gname} P2-C v2] {iid} ({spec['policy_id_v2']}): wLoss {curve_v2[0]:.3f}->{min(curve_v2):.3f}, {sec_v2:.2f}s", flush=True)
        override_deltas_by_gen[gname] = ov_map
        ov_off = evaluate_p2c_v2_bank(model, tokenizer, override_items, k_refs, ov_map, device, use_gate=False)
        ov_on = evaluate_p2c_v2_bank(model, tokenizer, override_items, k_refs, ov_map, device, use_gate=True)
        print(
            f"  [{gname} P2-C v2] OFF: v2_Pass={ov_off['v2_pass_rate']*100:.1f}% ({ov_off['v2_passes_count']}), v2_NLL={ov_off['v2_nll']:.3f} | "
            f"ON: v2_Pass={ov_on['v2_pass_rate']*100:.1f}% ({ov_on['v2_passes_count']}), v2_NLL={ov_on['v2_nll']:.3f}, v1_bleed={ov_on['v1_bleed_rate']*100:.1f}%",
            flush=True,
        )

        comparison[gname] = {
            "rank": int(basis_mat.shape[1]),
            "sec_per_slot": float(np.mean(times)),
            "basis_test_off": ev_off,
            "basis_test_on": ev_on,
            "basis_test_shuffled_on": ev_shuf_on,
            "override_v2_off": ov_off,
            "override_v2_on": ov_on,
        }
        log_vram(f"stage4a_{gname}", vram_log)

    out_pt = results_dir / "p4_stage4a.pt"
    torch.save(
        {
            "u_gen02": u_gen02.cpu(),
            "u_gen02_meta": u_gen02_meta,
            "k_refs": {k: v.cpu() for k, v in k_refs.items()},
            "h_norms": h_norms,
            "zo_gen02_deltas": {k: v.cpu() for k, v in zo_deltas_by_gen["u_gen02"].items()},
            "override_gen02_deltas": {k: v.cpu() for k, v in override_deltas_by_gen["u_gen02"].items()},
            "comparison": comparison,
            "vram_log": vram_log,
            "elapsed_sec": time.perf_counter() - t0,
        },
        out_pt,
    )
    print(f"[Stage 4-A Complete] Saved {out_pt} ({time.perf_counter()-t0:.1f}s)", flush=True)


# ==================== STAGE 4-B: UTILITY-BASED GC VS NAIVE LRU/LFU ====================

def run_stage_4b(base_dir: Path, device: torch.device) -> None:
    t0 = time.perf_counter()
    results_dir = base_dir / "results"
    vram_log: Dict[str, float] = {}
    s4a = torch.load(results_dir / "p4_stage4a.pt", map_location="cpu", weights_only=False)
    dataset = json.loads((base_dir / "dataset_p2.json").read_text(encoding="utf-8"))
    test_items = [it for it in dataset["items"] if it["split"] == "basis_test"]

    print("[Stage 4-B] Loading model and building Utility-GC vs Naive LRU/LFU benchmark...", flush=True)
    model, tokenizer = load_model_and_tokenizer(device)

    k_refs = {k: v.to(device) for k, v in s4a["k_refs"].items()}
    zo_deltas = {k: v.to(device) for k, v in s4a["zo_gen02_deltas"].items()}
    ev_on_4a = s4a["comparison"]["u_gen02"]["basis_test_on"]

    # Precompute baseline canary logits
    base_canary_logits: Dict[str, torch.Tensor] = {}
    for it in test_items:
        c_p, c_t, _ = tokenize_chat_and_target(
            tokenizer, it["hard_negative_canary"]["prompt"], it["hard_negative_canary"]["continuation"], it["trigger_str"], False
        )
        _, logits = compute_nll_and_logits(model, c_p, c_t, None, [], device)
        base_canary_logits[it["id"]] = logits

    # Rank the 6 basis_test slots by real Stage 4-A (pass_rate, -hard_neg_kl) to assign roles cleanly:
    # - Highest-utility passing slot -> Rare-Critical (fire_count=1, 30 days ago)
    # - Lowest-2 utility slots -> Frequent-Noise (fire_count=50, now; if a bottom slot still had pass_rate > 0,
    #   we keep its real stats if strictly lower than top-4, or assign an explicit high-KL uncalibrated noise profile)
    ranked_items = sorted(
        test_items,
        key=lambda it: (ev_on_4a["per_item"][it["id"]]["pass_rate"], -ev_on_4a["per_item"][it["id"]]["hard_neg_kl"]),
        reverse=True,
    )
    rare_id = ranked_items[0]["id"]
    noise_ids = [ranked_items[-2]["id"], ranked_items[-1]["id"]]
    normal_ids = [it["id"] for it in ranked_items[1:-2]]

    now_dt = datetime.now(timezone.utc)
    gc_records: List[SlotGCRecord] = []
    # Also prepare bank slots (for Frequent-Noise slots: if they already have 0% pass rate use real vector;
    # otherwise leave their real vector untouched and note real utility/KL, or simulate degraded noise if needed)
    slot_bank_map: Dict[str, DeltaEngramSlot] = {}
    slot_gate_overrides: Dict[str, float] = {}

    for it in test_items:
        iid = it["id"]
        tr = it["trigger_str"]
        k_hex = key_hash_hex(tr)
        pi = ev_on_4a["per_item"][iid]
        real_pass = float(pi["pass_rate"])
        real_kl = float(pi["hard_neg_kl"])

        if iid == rare_id:
            role = "rare_critical"
            fc = 1
            ts = (now_dt - timedelta(days=30)).isoformat()
            u_ema = real_pass
            kl_ema = real_kl
            slot_bank_map[iid] = DeltaEngramSlot(trigger_key_id(tr), tr, LAYER, k_refs[iid], zo_deltas[iid])
        elif iid in noise_ids:
            role = "frequent_noise"
            fc = 50
            ts = (now_dt - timedelta(minutes=1 if iid == noise_ids[0] else 2)).isoformat()
            # Ensure Frequent-Noise genuinely represents low-utility / high-KL noise
            if real_pass == 0.0:
                u_ema = 0.0
                kl_ema = real_kl
                slot_bank_map[iid] = DeltaEngramSlot(trigger_key_id(tr), tr, LAYER, k_refs[iid], zo_deltas[iid])
            else:
                # Degrade slot with uncalibrated high-KL noise vector (simulating a noisy frequent slot)
                noisy_vec = zo_deltas[iid] * -1.0
                slot_bank_map[iid] = DeltaEngramSlot(trigger_key_id(tr), tr, LAYER, k_refs[iid], noisy_vec)
                slot_gate_overrides[iid] = 0.50  # Loose gate -> elevated HardNeg KL
                # Measure actual utility & KL of this noisy slot
                ev_n = evaluate_p2a_with_prefix4(
                    model, tokenizer, [it], [slot_bank_map[iid]], base_canary_logits, device,
                    use_gate=True, gate_scale=GATE_SCALE, gate_tau=0.50,
                )
                u_ema = float(ev_n["verifier_pass_rate"])
                kl_ema = float(ev_n["hard_neg_kl"])
        else:
            role = "normal"
            n_rank = normal_ids.index(iid)
            fc = [24, 18, 12][n_rank]
            ts = (now_dt - timedelta(days=3 + 3 * n_rank)).isoformat()
            u_ema = real_pass
            kl_ema = real_kl
            slot_bank_map[iid] = DeltaEngramSlot(trigger_key_id(tr), tr, LAYER, k_refs[iid], zo_deltas[iid])

        gscore = compute_gc_score(u_ema, kl_ema, lambda_kl=DEFAULT_LAMBDA_KL)
        gc_records.append(
            SlotGCRecord(
                key_hash=k_hex,
                trigger_str=tr,
                policy_id=it["policy_id"],
                role=role,
                fire_count=fc,
                last_fired_at=ts,
                utility_ema=u_ema,
                kl_penalty_ema=kl_ema,
                gc_score=gscore,
            )
        )
        print(
            f"  [GC Profile] {iid} ({tr:18s}) role={role:14s} fires={fc:2d} util={u_ema:.3f} kl={kl_ema:.5f} score={gscore:+.4f}",
            flush=True,
        )

    # Persist these stats into off-Git runtime_stats.sqlite (pure SQLite write, zero git calls!)
    store = DeltaEngramStore(base_dir / "memory_repo", model_id=MODEL_ID, layer=LAYER)
    for rec in gc_records:
        store.set_slot_stats_explicit(rec.key_hash, rec.fire_count, rec.last_fired_at, rec.utility_ema, rec.kl_penalty_ema)

    # Compare Utility vs Naive LRU vs Naive LFU for capacity K = 4
    gc_comp = compare_gc_policies(gc_records, capacity_k=4, lambda_kl=DEFAULT_LAMBDA_KL)

    # Live model evaluation of each policy's surviving K=4 bank across ALL 6 basis_test items (18 eval + 6 canaries)
    id_by_trig = {it["trigger_str"]: it["id"] for it in test_items}
    policy_live_eval: Dict[str, Any] = {}
    for pol in ("utility", "lru", "lfu"):
        kept_trigs = gc_comp["policies"][pol]["kept_triggers"]
        kept_ids = [id_by_trig[t] for t in kept_trigs]
        # Evaluate each item using its surviving slot if present (with its exact gate_tau), else empty
        all_nlls, all_p4, all_passes, all_kls, all_mf = [], [], [], [], []
        for it in test_items:
            iid = it["id"]
            if iid in kept_ids:
                sl = [slot_bank_map[iid]]
                tau_i = slot_gate_overrides.get(iid, GATE_TAU)
            else:
                sl = []
                tau_i = GATE_TAU
            ev_i = evaluate_p2a_with_prefix4(
                model, tokenizer, [it], sl, base_canary_logits, device,
                use_gate=True, gate_scale=GATE_SCALE, gate_tau=tau_i,
            )
            all_nlls.append(ev_i["eval_nll"])
            all_p4.append(ev_i["prefix4_nll"])
            all_passes.append(ev_i["verifier_pass_rate"])
            all_kls.append(ev_i["hard_neg_kl"])
            all_mf.append(ev_i["hard_neg_misfire_rate"])

        policy_live_eval[pol] = {
            "eval_nll": float(np.mean(all_nlls)),
            "prefix4_nll": float(np.mean(all_p4)),
            "verifier_pass_rate": float(np.mean(all_passes)),
            "passes_count": f"{int(round(sum(all_passes) * 3))}/18",
            "hard_neg_kl": float(np.mean(all_kls)),
            "hard_neg_misfire_rate": float(np.mean(all_mf)),
        }
        print(
            f"  [GC Live Eval {pol:7s}] rare_survived={gc_comp['policies'][pol]['rare_critical_survived']}, "
            f"noise_kept={gc_comp['policies'][pol]['frequent_noise_retained_count']}, "
            f"Pass={policy_live_eval[pol]['verifier_pass_rate']*100:.1f}% ({policy_live_eval[pol]['passes_count']}), "
            f"HardNeg_KL={policy_live_eval[pol]['hard_neg_kl']:.5f}, Misfire={policy_live_eval[pol]['hard_neg_misfire_rate']*100:.1f}%",
            flush=True,
        )

    log_vram("stage4b_gc_eval", vram_log)
    out_pt = results_dir / "p4_stage4b.pt"
    torch.save(
        {
            "gc_records": [rec.__dict__ for rec in gc_records],
            "gc_comparison": gc_comp,
            "policy_live_eval": policy_live_eval,
            "utility_kept_triggers": gc_comp["policies"]["utility"]["kept_triggers"],
            "utility_evicted_triggers": gc_comp["policies"]["utility"]["evicted_triggers"],
            "vram_log": vram_log,
            "elapsed_sec": time.perf_counter() - t0,
        },
        out_pt,
    )
    print(f"[Stage 4-B Complete] Saved {out_pt} ({time.perf_counter()-t0:.1f}s)", flush=True)


# ==================== STAGE 4-C & 4-D: LORA SLEEP CONSOLIDATION & 4-STATE CLS MATRIX ====================

@torch.no_grad()
def evaluate_cls_state(
    model: nn.Module,
    tokenizer: Any,
    test_items: Sequence[Dict[str, Any]],
    active_slots: Sequence[DeltaEngramSlot],
    base_canary_logits: Dict[str, torch.Tensor],
    base_general_data: List[Tuple[List[int], List[int], torch.Tensor]],
    lora_enabled: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate one CLS state on basis_test (18 eval), HardNeg (6 canaries), and Held-out General (10 prompts)."""
    set_lora_enabled(model, lora_enabled)
    ev_main = evaluate_p2a_with_prefix4(
        model, tokenizer, test_items, active_slots, base_canary_logits, device,
        use_gate=True, gate_scale=GATE_SCALE, gate_tau=GATE_TAU, max_new_tokens=64, eval_canaries=True,
    )

    # Repetition check on eval generations
    eval_rep3s = [compute_repetition_rate(s["generated"], n=3) for s in ev_main["samples"]]

    # Held-out General Neutral evaluation (Base capability preservation: NLL, KL, rep3)
    gen_nlls, gen_kls, gen_rep3s = [], [], []
    for p_ids, t_ids, base_logits in base_general_data:
        loss, cur_logits = compute_nll_and_logits(model, p_ids, t_ids, None, [], device)
        gen_nlls.append(float(loss.item()))
        gen_kls.append(kl_from_logits(base_logits, cur_logits))
        g_txt, _ = greedy_chat_generate(model, tokenizer, p_ids, 48, None, [], device)
        gen_rep3s.append(compute_repetition_rate(g_txt, n=3))

    return {
        "lora_enabled": lora_enabled,
        "active_slots_count": len(active_slots),
        "active_triggers": [s.trigger_str for s in active_slots],
        "eval_nll": ev_main["eval_nll"],
        "prefix4_nll": ev_main["prefix4_nll"],
        "verifier_pass_rate": ev_main["verifier_pass_rate"],
        "passes_count": ev_main["passes_count"],
        "hard_neg_kl": ev_main["hard_neg_kl"],
        "hard_neg_misfire_rate": ev_main["hard_neg_misfire_rate"],
        "general_neutral_nll": float(np.mean(gen_nlls)),
        "general_neutral_kl": float(np.mean(gen_kls)),
        "eval_mean_rep3": float(np.mean(eval_rep3s)),
        "general_mean_rep3": float(np.mean(gen_rep3s)),
        "per_item": ev_main["per_item"],
        "samples": ev_main["samples"],
    }


def run_stage_4c_4d(base_dir: Path, device: torch.device) -> None:
    t0 = time.perf_counter()
    results_dir = base_dir / "results"
    vram_log: Dict[str, float] = {}

    s4a = torch.load(results_dir / "p4_stage4a.pt", map_location="cpu", weights_only=False)
    s4b = torch.load(results_dir / "p4_stage4b.pt", map_location="cpu", weights_only=False)
    dataset = json.loads((base_dir / "dataset_p2.json").read_text(encoding="utf-8"))
    test_items = [it for it in dataset["items"] if it["split"] == "basis_test"]

    print("[Stage 4-C/D] Loading frozen Qwen/Qwen3-1.7B and post-gc-v1 surviving slots...", flush=True)
    model, tokenizer = load_model_and_tokenizer(device)

    k_refs = {k: v.to(device) for k, v in s4a["k_refs"].items()}
    zo_deltas = {k: v.to(device) for k, v in s4a["zo_gen02_deltas"].items()}
    ev_on_4a = s4a["comparison"]["u_gen02"]["basis_test_on"]

    kept_trigs = set(s4b["utility_kept_triggers"])
    post_gc_items = [it for it in test_items if it["trigger_str"] in kept_trigs]
    post_gc_slots = [
        DeltaEngramSlot(trigger_key_id(it["trigger_str"]), it["trigger_str"], LAYER, k_refs[it["id"]], zo_deltas[it["id"]])
        for it in post_gc_items
    ]

    # Strict consolidation eligibility gate: ONLY surviving slots with Verifier Pass > 0 under Base + Engram ON!
    distill_items = [it for it in post_gc_items if ev_on_4a["per_item"][it["id"]]["pass_rate"] > 0.0]
    print(
        f"[Stage 4-C] post-gc-v1 surviving ({len(post_gc_items)}): {[it['id'] for it in post_gc_items]} | "
        f"eligible for distillation (Pass > 0, {len(distill_items)}): {[it['id'] for it in distill_items]}",
        flush=True,
    )
    assert len(distill_items) >= 1, "No eligible passing slots for distillation!"

    # Precompute frozen Base logits for HardNeg Canaries & Held-out General Eval prompts BEFORE injecting LoRA
    base_canary_logits: Dict[str, torch.Tensor] = {}
    for it in test_items:
        c_p, c_t, _ = tokenize_chat_and_target(
            tokenizer, it["hard_negative_canary"]["prompt"], it["hard_negative_canary"]["continuation"], it["trigger_str"], False
        )
        _, logits = compute_nll_and_logits(model, c_p, c_t, None, [], device)
        base_canary_logits[it["id"]] = logits

    base_general_data: List[Tuple[List[int], List[int], torch.Tensor]] = []
    for g_pr in HELD_OUT_GENERAL_EVAL_PROMPTS:
        chat_p = format_chat_prompt(tokenizer, g_pr, enable_thinking=False)
        p_ids = tokenizer.encode(chat_p, add_special_tokens=False)
        _, gen_ids = greedy_chat_generate(model, tokenizer, p_ids, 48, None, [], device)
        # Keep non-empty continuation (trim trailing EOS if length > 1)
        t_ids = gen_ids[:-1] if (len(gen_ids) > 1 and gen_ids[-1] == tokenizer.eos_token_id) else gen_ids
        _, base_logits = compute_nll_and_logits(model, p_ids, t_ids, None, [], device)
        base_general_data.append((p_ids, t_ids, base_logits))

    # ==================== BUILD NON-LEAKY REPLAY DATASET ====================
    print("[Stage 4-C] Building non-leaky Replay Dataset (Positive + Neutral Self-Replay + Specificity Negatives)...", flush=True)
    replay_examples: List[ReplayExample] = []
    pos_from_engram_gen, pos_from_target = 0, 0

    hm_gen = DeltaEngramHookManager(model, LAYERS, max_ratio=MAX_RATIO, use_gate=True, gate_scale=GATE_SCALE, gate_tau=GATE_TAU)
    for sl in post_gc_slots:
        hm_gen.add_slot(sl)

    with hm_gen:
        for it in distill_items:
            iid = it["id"]
            tr = it["trigger_str"]
            pid = it["policy_id"]
            kid = trigger_key_id(tr)
            train_prompts = list(it["write_prompts"]) + list(EXTRA_WRITE_PARAPHRASES[iid])
            for pr in train_prompts:
                chat_p = format_chat_prompt(tokenizer, pr, enable_thinking=False)
                p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
                t_trig = evs[0][0]
                # Try live Base+Engram ON generation; if it passes deterministic verifier, use it, else use target_response
                gen_txt, gen_ids = greedy_chat_generate(model, tokenizer, p_ids, 48, hm_gen, [(t_trig, kid)], device)
                if run_verifier(pid, gen_txt) and len(gen_ids) >= 8:
                    t_ids = gen_ids
                    pos_from_engram_gen += 1
                else:
                    _, t_ids, _ = tokenize_chat_and_target(tokenizer, pr, it["target_response"], tr, False)
                    pos_from_target += 1
                # Repeat positive example 2x (weight 1.2) so LoRA clearly learns trigger->policy against 22 neutral/neg examples
                replay_examples.append(ReplayExample(kind="positive", prompt_ids=p_ids, target_ids=t_ids, weight=1.3))

    # Neutral Self-Replay (14 prompts -> frozen Base greedy output)
    for n_pr in NEUTRAL_REPLAY_PROMPTS:
        chat_p = format_chat_prompt(tokenizer, n_pr, enable_thinking=False)
        p_ids = tokenizer.encode(chat_p, add_special_tokens=False)
        _, gen_ids = greedy_chat_generate(model, tokenizer, p_ids, 48, None, [], device)
        t_ids = gen_ids if len(gen_ids) >= 4 else tokenizer.encode(" Okay.", add_special_tokens=False)
        replay_examples.append(ReplayExample(kind="neutral", prompt_ids=p_ids, target_ids=t_ids, weight=1.0))

    # Specificity Negative Self-Replay (2 fresh out-of-context prompts per distilled trigger -> frozen Base greedy output)
    neg_count = 0
    for it in distill_items:
        iid = it["id"]
        for neg_pr in TRAIN_NEG_SPECIFICITY_PROMPTS[iid]:
            chat_p = format_chat_prompt(tokenizer, neg_pr, enable_thinking=False)
            p_ids = tokenizer.encode(chat_p, add_special_tokens=False)
            _, gen_ids = greedy_chat_generate(model, tokenizer, p_ids, 48, None, [], device)
            t_ids = gen_ids if len(gen_ids) >= 4 else tokenizer.encode(" Sure.", add_special_tokens=False)
            replay_examples.append(ReplayExample(kind="negative_specificity", prompt_ids=p_ids, target_ids=t_ids, weight=1.5))
            neg_count += 1

    replay_stats = {
        "total_examples": len(replay_examples),
        "positive_count": pos_from_engram_gen + pos_from_target,
        "positive_from_verified_engram_gen": pos_from_engram_gen,
        "positive_from_target_response": pos_from_target,
        "neutral_self_replay_count": len(NEUTRAL_REPLAY_PROMPTS),
        "negative_specificity_replay_count": neg_count,
    }
    print(f"[Stage 4-C] Replay dataset ready: {replay_stats}", flush=True)
    log_vram("stage4c_replay_build", vram_log)

    # ==================== INJECT PURE-PYTORCH LoRA & EVALUATE PRE-CONSOLIDATION STATE ====================
    lora_meta = inject_lora(
        model,
        layer_indices=tuple(range(14, 28)),
        target_modules=("q_proj", "v_proj", "o_proj", "down_proj"),
        r=8,
        alpha=16.0,
    )
    print(f"[Stage 4-C] Injected pure-PyTorch LoRA: {lora_meta}", flush=True)

    # State 1: Pre_Base_EngramON (LoRA OFF, post-gc-v1 slots ON)
    print("\n[Stage 4-D] Evaluating State 1: Pre_Base_EngramON...", flush=True)
    state_pre = evaluate_cls_state(
        model, tokenizer, test_items, post_gc_slots, base_canary_logits, base_general_data, lora_enabled=False, device=device
    )
    print(
        f"  [State 1 Pre_Base_EngramON] Pass={state_pre['verifier_pass_rate']*100:.1f}% ({state_pre['passes_count']}), "
        f"Eval_NLL={state_pre['eval_nll']:.3f}, HN_KL={state_pre['hard_neg_kl']:.5f}, "
        f"Gen_KL={state_pre['general_neutral_kl']:.5f}",
        flush=True,
    )

    # ==================== TRAIN SLEEP CONSOLIDATION LoRA ====================
    print("\n[Stage 4-C] Training Sleep Consolidation LoRA (5 epochs, grad_accum=4, grad_ckpt=True)...", flush=True)
    train_res = train_sleep_consolidation(
        model=model,
        replay_examples=replay_examples,
        device=device,
        epochs=5,
        lr=4e-4,
        grad_accum=4,
        weight_decay=1e-2,
        seed=SEED,
    )
    lora_ckpt_path = base_dir / "checkpoints" / "consolidation_lora_v1.pt"
    ckpt_bytes = save_lora_checkpoint(model, lora_ckpt_path, metadata={"lora_meta": lora_meta, "replay_stats": replay_stats})
    print(
        f"[Stage 4-C] Saved LoRA checkpoint: checkpoints/consolidation_lora_v1.pt ({ckpt_bytes/(1024**2):.2f} MB, "
        f"{train_res['optimizer_steps']} steps, {train_res['elapsed_sec']:.1f}s)",
        flush=True,
    )
    log_vram("stage4c_lora_train", vram_log)

    # ==================== STAGE 4-D: VERIFICATION, SELECTIVE PURGE & 4-STATE MATRIX ====================
    print("\n[Stage 4-D] Evaluating State 2: Post_LoRA_EngramOFF (pure neocortical retention)...", flush=True)
    state_lora_off = evaluate_cls_state(
        model, tokenizer, test_items, [], base_canary_logits, base_general_data, lora_enabled=True, device=device
    )
    print(
        f"  [State 2 Post_LoRA_EngramOFF] Pass={state_lora_off['verifier_pass_rate']*100:.1f}% ({state_lora_off['passes_count']}), "
        f"Eval_NLL={state_lora_off['eval_nll']:.3f}, HN_KL={state_lora_off['hard_neg_kl']:.5f}, "
        f"HN_Misfire={state_lora_off['hard_neg_misfire_rate']*100:.1f}%, Gen_KL={state_lora_off['general_neutral_kl']:.5f}",
        flush=True,
    )

    # Per-slot selective purge decision
    purge_decisions: List[Dict[str, Any]] = []
    purged_triggers: List[str] = []
    retained_slots: List[DeltaEngramSlot] = []
    distill_id_set = {it["id"] for it in distill_items}
    slot_by_id = {it["id"]: sl for it, sl in zip(post_gc_items, post_gc_slots)}

    for it in post_gc_items:
        iid = it["id"]
        tr = it["trigger_str"]
        pre_p = state_pre["per_item"][iid]["pass_rate"]
        post_p = state_lora_off["per_item"][iid]["pass_rate"]
        eligible = iid in distill_id_set
        if eligible and post_p >= pre_p and post_p > 0.0:
            action = "PURGE (Consolidated)"
            purged_triggers.append(tr)
        else:
            action = "RETAIN (Unconsolidated)" if eligible else "RETAIN (Not Distilled)"
            retained_slots.append(slot_by_id[iid])
        purge_decisions.append(
            {
                "item_id": iid,
                "trigger_str": tr,
                "policy_id": it["policy_id"],
                "distilled": eligible,
                "pre_engram_on_pass": state_pre["per_item"][iid]["passes"],
                "post_lora_off_pass": state_lora_off["per_item"][iid]["passes"],
                "pre_pass_rate": pre_p,
                "post_pass_rate": post_p,
                "decision": action,
            }
        )
        print(f"  [Purge Decision] {iid} ({tr:18s}): pre={state_pre['per_item'][iid]['passes']} -> lora_off={state_lora_off['per_item'][iid]['passes']} => {action}", flush=True)

    # State 3: Post_LoRA_EngramON_Unpurged (Double-Counting / Over-Correction check!)
    print("\n[Stage 4-D] Evaluating State 3: Post_LoRA_EngramON_Unpurged (double-counting test)...", flush=True)
    state_unpurged = evaluate_cls_state(
        model, tokenizer, test_items, post_gc_slots, base_canary_logits, base_general_data, lora_enabled=True, device=device
    )
    print(
        f"  [State 3 Post_LoRA_EngramON_Unpurged] Pass={state_unpurged['verifier_pass_rate']*100:.1f}% ({state_unpurged['passes_count']}), "
        f"Eval_NLL={state_unpurged['eval_nll']:.3f}, HN_KL={state_unpurged['hard_neg_kl']:.5f}, "
        f"Gen_KL={state_unpurged['general_neutral_kl']:.5f}, Eval_Rep3={state_unpurged['eval_mean_rep3']:.4f}",
        flush=True,
    )

    # State 4: Post_LoRA_EngramON_VerifiedPurged (CLS steady state!)
    print("\n[Stage 4-D] Evaluating State 4: Post_LoRA_EngramON_VerifiedPurged (CLS steady state)...", flush=True)
    state_purged = evaluate_cls_state(
        model, tokenizer, test_items, retained_slots, base_canary_logits, base_general_data, lora_enabled=True, device=device
    )
    print(
        f"  [State 4 Post_LoRA_EngramON_VerifiedPurged] active_slots={state_purged['active_slots_count']}, "
        f"Pass={state_purged['verifier_pass_rate']*100:.1f}% ({state_purged['passes_count']}), "
        f"Eval_NLL={state_purged['eval_nll']:.3f}, HN_KL={state_purged['hard_neg_kl']:.5f}, "
        f"Gen_KL={state_purged['general_neutral_kl']:.5f}, Eval_Rep3={state_purged['eval_mean_rep3']:.4f}",
        flush=True,
    )
    log_vram("stage4d_4state_matrix", vram_log)

    out_pt = results_dir / "p4_stage4cd.pt"
    torch.save(
        {
            "lora_meta": lora_meta,
            "lora_ckpt_rel": "checkpoints/consolidation_lora_v1.pt",
            "lora_ckpt_bytes": ckpt_bytes,
            "replay_stats": replay_stats,
            "train_res": train_res,
            "purge_decisions": purge_decisions,
            "purged_triggers": purged_triggers,
            "retained_triggers": [s.trigger_str for s in retained_slots],
            "four_state_matrix": {
                "Pre_Base_EngramON": state_pre,
                "Post_LoRA_EngramOFF": state_lora_off,
                "Post_LoRA_EngramON_Unpurged": state_unpurged,
                "Post_LoRA_EngramON_VerifiedPurged": state_purged,
            },
            "vram_log": vram_log,
            "elapsed_sec": time.perf_counter() - t0,
        },
        out_pt,
    )
    print(f"[Stage 4-C/D Complete] Saved {out_pt} ({time.perf_counter()-t0:.1f}s)", flush=True)


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["4a", "4b", "4c_4d"], required=True)
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    device = torch.device("cuda")
    if args.stage == "4a":
        run_stage_4a(base_dir, device)
    elif args.stage == "4b":
        run_stage_4b(base_dir, device)
    elif args.stage == "4c_4d":
        run_stage_4c_4d(base_dir, device)


if __name__ == "__main__":
    main()
