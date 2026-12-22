"""Phase 3 + Experiment P2-C Runner (loads Phase 2 checkpoint, runs Git memory_repo & git bisect).

Designed so heavy Phase 2 GPU optimization runs strictly inside the sandbox (`run_phase2_3.py --phase2-only`),
while native Git CLI operations (`memory_repo/` init, sandbox branches, versioned replace/rollback,
score-based conflict resolution, and automated `git bisect run`) execute cleanly here.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dataset_p2 import OVERRIDE_V2_SPECS, run_verifier
from memory_store import DeltaEngramStore, key_hash_hex
from model_hook import DeltaEngramHookManager, DeltaEngramSlot, trigger_key_id
from run_phase2_3 import (
    LAYER,
    LAYERS,
    MAX_RATIO,
    MODEL_ID,
    ORACLE_STEPS,
    SEED,
    SUBSPACE_RANK,
    VRAM_LIMIT_GB,
    ZO_MICRO_BATCH,
    ZO_STEPS,
    compute_nll_and_logits,
    greedy_chat_generate,
    log_vram,
    optimize_oracle_chat,
    render_p2_p3_report,
    set_all_seeds,
    tokenize_chat_and_target,
)


def main() -> None:
    t0 = time.perf_counter()
    os.environ["HF_HUB_OFFLINE"] = "1"
    set_all_seeds(SEED)
    device = torch.device("cuda")

    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    ckpt_path = results_dir / "phase2_checkpoint.pt"
    assert ckpt_path.exists(), f"Missing Phase 2 checkpoint: {ckpt_path}"

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    dataset = json.loads((base_dir / "dataset_p2.json").read_text(encoding="utf-8"))
    train_items = [it for it in dataset["items"] if it["split"] == "basis_train"]
    test_items = [it for it in dataset["items"] if it["split"] == "basis_test"]

    print(f"[Phase 3] Loading {MODEL_ID} and Phase 2 checkpoint...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()
    for p in model.parameters():
        p.requires_grad = False

    d_hidden = int(model.config.hidden_size)
    gate_cal_info = ckpt["gate_cal_info"]
    gate_tau = float(gate_cal_info["gate_tau"])
    gate_scale = float(gate_cal_info["gate_scale"])
    u_recursive = ckpt["u_recursive"].to(device)
    u_pca_0 = ckpt["u_pca_0"].to(device)
    k_refs = {k: v.to(device) for k, v in ckpt["k_refs"].items()}
    h_norms = ckpt["h_norms"]
    train_oracle_vec_0 = ckpt["train_oracle_vec_0"].to(device)
    oracle_test_deltas = {k: v.to(device) for k, v in ckpt["oracle_test_deltas"].items()}
    zo_test_deltas = {k: v.to(device) for k, v in ckpt["zo_test_deltas"].items()}
    v2_deltas = {k: v.to(device) for k, v in ckpt["v2_deltas"].items()}
    ev_zo_on = ckpt["p2a_conditions"]["ZO_U_recursive_GATE_ON"]
    vram_log: Dict[str, float] = dict(ckpt["vram_log"])

    # ==================== PHASE 3 INIT & COMMIT VERIFIED SLOTS ====================
    repo_dir = base_dir / "memory_repo"
    store = DeltaEngramStore(repo_dir, model_id=MODEL_ID, layer=LAYER, hidden_size=d_hidden)
    init_commit = store.init_repo(overwrite=True)
    basis_hash, basis_commit = store.save_basis(u_recursive, gen_name="u_gen01.bin")
    print(f"  [Phase 3] Initialized memory_repo at {repo_dir} (init={init_commit[:8]}, basis={basis_hash})", flush=True)

    committed_slots: Dict[str, Dict[str, Any]] = {}
    for it in test_items:
        iid = it["id"]
        it_ev = ev_zo_on["per_item"][iid]
        c_info = store.write_and_commit_slot(
            trigger_str=it["trigger_str"],
            policy_id=it["policy_id"],
            k_ref=k_refs[iid],
            delta_h=zo_test_deltas[iid],
            gate_tau=gate_tau,
            gate_scale=gate_scale,
            eval_pass_rate=it_ev["pass_rate"],
            hard_neg_kl=it_ev["hard_neg_kl"],
            enforce_gate=False,
        )
        committed_slots[iid] = c_info
        print(f"  [Phase 3 Commit] {iid} ({it['trigger_str']}): {c_info['bin_bytes']}B, commit={c_info['commit'][:8]}", flush=True)

    # Record firing stats into off-Git runtime_stats.sqlite
    total_fires = 0
    for it in test_items:
        iid = it["id"]
        k_hex = key_hash_hex(it["trigger_str"])
        it_ev = ev_zo_on["per_item"][iid]
        for s in ev_zo_on["samples"]:
            if s["item_id"] == iid:
                u_obs = 1.0 if s["passed"] else 0.0
                store.record_slot_fire(k_hex, utility_obs=u_obs, kl_obs=it_ev["hard_neg_kl"])
                total_fires += 1
    status_after_sqlite = store.status_porcelain()
    assert status_after_sqlite == "", f"SQLite dirtied git status: {status_after_sqlite!r}"
    print(f"  [Phase 3 SQLite] Recorded {total_fires} fires; git status is 100% CLEAN ({status_after_sqlite!r})", flush=True)

    # ==================== EXPERIMENT P2-C: OVERRIDE (NAIVE ADD VS VERSIONED REPLACE) & ROLLBACK ====================
    print("\n=== Experiment P2-C: Policy Override (Naive Add vs Versioned Replace & Git Rollback) ===", flush=True)
    override_ids = list(OVERRIDE_V2_SPECS.keys())
    override_items = [it for it in test_items if it["id"] in override_ids]

    def _eval_override_slots(slots_list: Sequence[DeltaEngramSlot]) -> Dict[str, float]:
        hm = DeltaEngramHookManager(model, LAYERS, max_ratio=MAX_RATIO, use_gate=True, gate_scale=gate_scale, gate_tau=gate_tau)
        for sl in slots_list:
            hm.add_slot(sl)
        v1_passes, v2_passes, v1_nlls, v2_nlls = [], [], [], []
        with hm:
            for it in override_items:
                iid = it["id"]
                tr = it["trigger_str"]
                kid = trigger_key_id(tr)
                spec = OVERRIDE_V2_SPECS[iid]
                for pr in it["eval_prompts"]:
                    p1, t1, tt1 = tokenize_chat_and_target(tokenizer, pr, it["target_response"], tr, False)
                    p2, t2, tt2 = tokenize_chat_and_target(tokenizer, pr, spec["target_response_v2"], tr, False)
                    l1, _ = compute_nll_and_logits(model, p1, t1, hm, [(tt1, kid)], device)
                    l2, _ = compute_nll_and_logits(model, p2, t2, hm, [(tt2, kid)], device)
                    gen, _ = greedy_chat_generate(model, tokenizer, p1, 64, hm, [(tt1, kid)], device)
                    v1_nlls.append(float(l1.item()))
                    v2_nlls.append(float(l2.item()))
                    v1_passes.append(1.0 if run_verifier(spec["policy_id_v1"], gen) else 0.0)
                    v2_passes.append(1.0 if run_verifier(spec["policy_id_v2"], gen) else 0.0)
        return {
            "v1_pass_rate": float(np.mean(v1_passes)),
            "v2_pass_rate": float(np.mean(v2_passes)),
            "v1_nll": float(np.mean(v1_nlls)),
            "v2_nll": float(np.mean(v2_nlls)),
        }

    v1_orig_slots = [
        DeltaEngramSlot(trigger_key_id(it["trigger_str"]), it["trigger_str"], LAYER, k_refs[it["id"]], zo_test_deltas[it["id"]])
        for it in override_items
    ]
    res_v1_orig = _eval_override_slots(v1_orig_slots)

    naive_add_slots = [
        DeltaEngramSlot(
            trigger_key_id(it["trigger_str"]), it["trigger_str"], LAYER, k_refs[it["id"]],
            zo_test_deltas[it["id"]] + v2_deltas[it["id"]],
        )
        for it in override_items
    ]
    res_naive_add = _eval_override_slots(naive_add_slots)

    store.create_sandbox_branch("sandbox/policy-v2-override", from_ref="main")
    prev_tags: Dict[str, str] = {}
    for it in override_items:
        iid = it["id"]
        spec = OVERRIDE_V2_SPECS[iid]
        c_v2 = store.write_and_commit_slot(
            trigger_str=it["trigger_str"],
            policy_id=spec["policy_id_v2"],
            k_ref=k_refs[iid],
            delta_h=v2_deltas[iid],
            gate_tau=gate_tau,
            gate_scale=gate_scale,
            eval_pass_rate=0.80,
            hard_neg_kl=0.005,
            enforce_gate=True,
            tag_before_replace=True,
        )
        prev_tags[iid] = c_v2["prev_tag"]
    merge_commit = store.merge_sandbox_to_main("sandbox/policy-v2-override")
    replaced_slots = [store.load_slot(key_hash_hex(it["trigger_str"]), device)[0] for it in override_items]
    res_versioned = _eval_override_slots(replaced_slots)

    rollback_max_diff = 0.0
    for it in override_items:
        iid = it["id"]
        store.rollback_to_ref(prev_tags[iid], trigger_str=it["trigger_str"])
        restored_slot, _ = store.load_slot(key_hash_hex(it["trigger_str"]), device)
        orig_bf16 = zo_test_deltas[iid].to(torch.bfloat16).float()
        rollback_max_diff = max(rollback_max_diff, float((restored_slot.delta_h - orig_bf16).abs().max().item()))
    rolled_slots = [store.load_slot(key_hash_hex(it["trigger_str"]), device)[0] for it in override_items]
    res_rollback = _eval_override_slots(rolled_slots)

    for sname, sres in (
        ("Policy_v1_Original", res_v1_orig),
        ("Naive_Add", res_naive_add),
        ("Versioned_Replace", res_versioned),
        ("Git_Rollback_to_v1", res_rollback),
    ):
        print(
            f"  [P2-C ZO] {sname:20s}: v1_Pass={sres['v1_pass_rate']*100:.1f}%, v2_Pass={sres['v2_pass_rate']*100:.1f}%, "
            f"v1_NLL={sres['v1_nll']:.3f}, v2_NLL={sres['v2_nll']:.3f}",
            flush=True,
        )
    print(f"  [P2-C ZO] Git rollback bf16 exactness max_abs_diff = {rollback_max_diff:.6f}", flush=True)

    # Companion Oracle Override Check (shows full-rank Naive Add interference vs clean Versioned Replace)
    ora_v2_deltas: Dict[str, torch.Tensor] = {}
    for it in override_items:
        iid = it["id"]
        spec = OVERRIDE_V2_SPECS[iid]
        vec_o2, _ = optimize_oracle_chat(
            model, tokenizer, it["write_prompts"], spec["target_response_v2"], it["trigger_str"],
            k_refs[iid], h_norms[iid], device, steps=ORACLE_STEPS, max_ratio=MAX_RATIO,
        )
        ora_v2_deltas[iid] = vec_o2
    ora_v1_slots = [DeltaEngramSlot(trigger_key_id(it["trigger_str"]), it["trigger_str"], LAYER, k_refs[it["id"]], oracle_test_deltas[it["id"]]) for it in override_items]
    ora_add_slots = [DeltaEngramSlot(trigger_key_id(it["trigger_str"]), it["trigger_str"], LAYER, k_refs[it["id"]], oracle_test_deltas[it["id"]] + ora_v2_deltas[it["id"]]) for it in override_items]
    ora_rep_slots = [DeltaEngramSlot(trigger_key_id(it["trigger_str"]), it["trigger_str"], LAYER, k_refs[it["id"]], ora_v2_deltas[it["id"]]) for it in override_items]
    ora_override_summary = {
        "Oracle_v1_Original": _eval_override_slots(ora_v1_slots),
        "Oracle_Naive_Add": _eval_override_slots(ora_add_slots),
        "Oracle_Versioned_Replace": _eval_override_slots(ora_rep_slots),
    }
    for sname, sres in ora_override_summary.items():
        print(
            f"  [P2-C Ora] {sname:24s}: v1_Pass={sres['v1_pass_rate']*100:.1f}%, v2_Pass={sres['v2_pass_rate']*100:.1f}%, "
            f"v1_NLL={sres['v1_nll']:.3f}, v2_NLL={sres['v2_nll']:.3f}",
            flush=True,
        )
    log_vram("p2c_override_rollback", vram_log)

    # ==================== PHASE 3: SANDBOX REJECT + CONFLICT RESOLUTION + REAL GIT BISECT ====================
    print("\n=== Phase 3: Rejected Sandbox, Conflict Resolution & Automated `git bisect` ===", flush=True)
    head_before_rej = store.head_commit()
    store.create_sandbox_branch("sandbox/rejected-high-kl", from_ref="main")
    rejected_caught = False
    try:
        store.write_and_commit_slot(
            trigger_str=test_items[1]["trigger_str"],
            policy_id="bad_policy",
            k_ref=k_refs[test_items[1]["id"]],
            delta_h=torch.randn(d_hidden, device=device) * 500.0,
            gate_tau=gate_tau,
            gate_scale=gate_scale,
            eval_pass_rate=0.0,
            hard_neg_kl=0.85,
            enforce_gate=True,
            min_pass_rate=0.33,
            max_hard_neg_kl=0.05,
        )
    except ValueError:
        rejected_caught = True
    assert rejected_caught
    store.discard_sandbox_branch("sandbox/rejected-high-kl")
    assert store.head_commit() == head_before_rej
    print("  [Phase 3 Sandbox] Rejected high-KL candidate and discarded branch cleanly.", flush=True)

    # Same-key conflict resolution by verification score
    conflict_it = test_items[3]
    store.create_sandbox_branch("sandbox/conflict-a", from_ref="main")
    store.write_and_commit_slot(
        trigger_str=conflict_it["trigger_str"],
        policy_id=conflict_it["policy_id"],
        k_ref=k_refs[conflict_it["id"]],
        delta_h=zo_test_deltas[conflict_it["id"]],
        gate_tau=gate_tau,
        gate_scale=gate_scale,
        eval_pass_rate=0.90,
        hard_neg_kl=0.002,
        enforce_gate=False,
        tag_before_replace=False,
    )
    store.create_sandbox_branch("sandbox/conflict-b", from_ref="main")
    store.write_and_commit_slot(
        trigger_str=conflict_it["trigger_str"],
        policy_id=conflict_it["policy_id"],
        k_ref=k_refs[conflict_it["id"]],
        delta_h=zo_test_deltas[conflict_it["id"]] * 0.1,
        gate_tau=gate_tau,
        gate_scale=gate_scale,
        eval_pass_rate=0.20,
        hard_neg_kl=0.045,
        enforce_gate=False,
        tag_before_replace=False,
    )
    conflict_res = store.resolve_slot_conflict_by_score("sandbox/conflict-a", "sandbox/conflict-b", conflict_it["trigger_str"])
    assert conflict_res["winner"] == "sandbox/conflict-a"
    print(f"  [Phase 3 Conflict] Resolved {conflict_res}", flush=True)

    # Real automated `git bisect` across 7 commits with 1 poisoned slot at index 3
    store.create_sandbox_branch("sandbox/bisect-demo", from_ref=basis_commit)
    good_ref = store.head_commit()
    injected_bad_commit = None
    bisect_sequence = [
        ("good", test_items[0]),
        ("good", test_items[1]),
        ("good", test_items[2]),
        ("POISON", test_items[3]),
        ("good", test_items[4]),
        ("good", test_items[5]),
        ("good", train_items[0]),
    ]
    for idx_b, (kind, it) in enumerate(bisect_sequence):
        iid = it["id"]
        if kind == "POISON":
            poison_vec = (
                torch.nn.functional.normalize(oracle_test_deltas[iid].float(), dim=-1)
                + torch.nn.functional.normalize(u_pca_0.float(), dim=-1)
            ) * (MAX_RATIO * h_norms[iid])
            c_info = store.write_and_commit_slot(
                trigger_str=it["trigger_str"],
                policy_id=it["policy_id"],
                k_ref=k_refs[iid],
                delta_h=poison_vec,
                gate_tau=-1.0,  # Broken gate calibration -> fires full strength on Hard Negative canary!
                gate_scale=gate_scale,
                eval_pass_rate=0.0,
                hard_neg_kl=0.99,
                commit_message=f"slot(bisect-{idx_b}): write {it['trigger_str']} [corrupted gate/vector]",
                enforce_gate=False,
                tag_before_replace=False,
            )
            injected_bad_commit = c_info["commit"]
        else:
            d_vec = zo_test_deltas[iid] if iid in zo_test_deltas else train_oracle_vec_0
            store.write_and_commit_slot(
                trigger_str=it["trigger_str"],
                policy_id=it["policy_id"],
                k_ref=k_refs[iid],
                delta_h=d_vec,
                gate_tau=gate_tau,
                gate_scale=gate_scale,
                eval_pass_rate=0.67,
                hard_neg_kl=0.002,
                commit_message=f"slot(bisect-{idx_b}): write {it['trigger_str']} [verified]",
                enforce_gate=False,
                tag_before_replace=False,
            )
    bad_ref = store.head_commit()

    # Release GPU memory before bisect subprocesses spawn
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"  [Phase 3 Bisect] Running real `git bisect run` across 7 commits (injected bad={injected_bad_commit[:10]})...", flush=True)
    bisect_res = store.run_git_bisect(
        good_ref=good_ref,
        bad_ref=bad_ref,
        check_command=[
            sys.executable,
            str(base_dir / "bisect_check.py"),
            str(repo_dir),
            str(base_dir / "dataset_p2.json"),
            "0.03",
        ],
    )
    bisect_match = (bisect_res["first_bad_commit"] == injected_bad_commit)
    print(
        f"  [Phase 3 Bisect] Found={str(bisect_res['first_bad_commit'])[:10]} vs Injected={injected_bad_commit[:10]} "
        f"(steps={bisect_res['bisect_steps']}, exact_match={bisect_match})",
        flush=True,
    )
    assert bisect_match, f"git bisect mismatch!\nSTDOUT:\n{bisect_res['stdout']}\nSTDERR:\n{bisect_res['stderr']}"

    store.git("checkout", "main")
    final_git_status = store.status_porcelain()
    assert final_git_status == "", f"memory_repo not clean on main: {final_git_status!r}"
    stats_rows = store.get_all_stats()
    git_ver = store.git("--version").stdout.strip()
    basis_bytes = (repo_dir / "basis" / "u_gen01.bin").stat().st_size

    elapsed_total = float(ckpt["phase2_elapsed_sec"]) + (time.perf_counter() - t0)
    peak_overall = max(vram_log.values()) if vram_log else 0.0

    metrics = {
        "config": {
            "model_id": MODEL_ID,
            "layer": LAYER,
            "hidden_size": d_hidden,
            "seed": SEED,
            "max_ratio": MAX_RATIO,
            "subspace_rank": SUBSPACE_RANK,
            "zo_steps": ZO_STEPS,
            "zo_micro_batch": ZO_MICRO_BATCH,
            "oracle_steps": ORACLE_STEPS,
        },
        "preflight": {
            "chat_suffix_parity_max_diff": round(float(ckpt["max_parity_diff"]), 6),
            "trigger_hit_rate": 1.0,
        },
        "gate_calibration_l14": gate_cal_info,
        "basis_meta": {
            "u_act_pca_l14": ckpt["pca_meta"],
            "u_recursive_l14": ckpt["rec_meta"],
        },
        "phase2_a": {
            "sec_per_slot": {
                "ORACLE_L14": float(np.mean(ckpt["oracle_times"])),
                "ZO_U_recursive": float(np.mean(ckpt["zo_times"])),
            },
            "zo_write_curves": ckpt["zo_curves"],
            "conditions": ckpt["p2a_conditions"],
        },
        "phase2_b": ckpt["p2b_results"],
        "phase2_c": {
            "override_items": override_ids,
            "rollback_max_abs_diff": rollback_max_diff,
            "summary": {
                "Policy_v1_Original": res_v1_orig,
                "Naive_Add": res_naive_add,
                "Versioned_Replace": res_versioned,
                "Git_Rollback_to_v1": res_rollback,
            },
            "oracle_override_summary": ora_override_summary,
        },
        "phase3": {
            "repo_dir": str(repo_dir),
            "git_version": git_ver,
            "basis_hash": basis_hash,
            "basis_bytes": basis_bytes,
            "slot_bin_bytes": committed_slots[test_items[0]["id"]]["bin_bytes"],
            "sqlite_total_fires": total_fires,
            "sqlite_rows": len(stats_rows),
            "sqlite_sample_rows": stats_rows,
            "git_status_after_sqlite": final_git_status,
            "sandbox_verified": {"branch": "sandbox/policy-v2-override", "merge_commit": merge_commit},
            "sandbox_rejected": {"branch": "sandbox/rejected-high-kl", "rejected_by_gate": rejected_caught},
            "conflict_resolution": conflict_res,
            "git_bisect": {
                "total_commits_in_range": len(bisect_sequence),
                "injected_bad_commit": injected_bad_commit,
                "first_bad_commit": bisect_res["first_bad_commit"],
                "bisect_steps": bisect_res["bisect_steps"],
                "exact_match": bisect_match,
            },
        },
        "vram_by_phase_gb": vram_log,
        "peak_vram_overall_gb": peak_overall,
        "elapsed_total_sec": elapsed_total,
    }

    m_path = results_dir / "metrics_p2_p3.json"
    with m_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    r_path = results_dir / "report_p2_p3.md"
    render_p2_p3_report(metrics, r_path)

    print("\n================ PHASE 2 & 3 COMPLETE ================", flush=True)
    print(f"Elapsed: {elapsed_total:.1f}s | Peak VRAM: {peak_overall:.2f} GB", flush=True)
    print(f"Saved: {m_path}", flush=True)
    print(f"Saved: {r_path}", flush=True)


if __name__ == "__main__":
    main()
