"""CPU-only unit tests for the Delta-Engram RSI public release package.

Verifies without GPU or model downloads:
  1. DeltaEngramStore (memory_repo): 8KB BF16 slot serialization, off-Git SQLite isolation,
     sandbox branch merge/discard, score-based conflict resolution, bit-exact Git rollback,
     and real native `git bisect run` locating a corrupted slot in O(log N) steps.
  2. basis_manager: orthogonal extension (u_gen01 -> u_gen02) with FP32 & BF16 orthonormality < 1e-3.
  3. gc_manager: Utility-Based GC vs Naive LRU/LFU Rare-Critical preservation.
  4. lora_consolidator: pure-PyTorch LoRALinear zero-init, toggle, and BF16 save/load parity.
  5. dataset_p2: all 12 behavioral targets and 2 override targets pass deterministic verifiers.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from basis_manager import check_orthonormality, extend_basis_orthogonal
from dataset_p2 import OVERRIDE_V2_SPECS, RAW_P2_ITEMS, run_verifier
from gc_manager import SlotGCRecord, compare_gc_policies, compute_gc_score
from lora_consolidator import LoRALinear, load_lora_checkpoint, save_lora_checkpoint, set_lora_enabled
from memory_store import DeltaEngramStore, key_hash_hex


def _rm_readonly(func, path, _exc_info) -> None:
    os.chmod(path, 0o777)
    func(path)


def test_memory_store_git_sqlite_and_bisect() -> None:
    torch.manual_seed(42)
    d = 2048
    td = Path(tempfile.mkdtemp(prefix="delta_engram_cpu_test_"))
    try:
        repo_dir = td / "memory_repo"
        store = DeltaEngramStore(repo_dir, model_id="Qwen/Qwen3-1.7B", layer=14, hidden_size=d)
        store.init_repo(overwrite=True)

        # 1. Save & reload exploration basis
        q, _ = torch.linalg.qr(torch.randn(d, 32), mode="reduced")
        b_hash, basis_commit = store.save_basis(q, gen_name="u_gen01.bin")
        q_loaded = store.load_basis(device=torch.device("cpu"))
        assert q_loaded.shape == (d, 32)
        assert check_orthonormality(q_loaded) < 1e-3

        # 2. Atomic 8KB slot write + off-Git SQLite isolation
        k_ref = torch.randn(d)
        delta_v1 = torch.randn(d)
        c1 = store.write_and_commit_slot(
            trigger_str="albatross_cfg_v4",
            policy_id="yaml_block",
            k_ref=k_ref,
            delta_h=delta_v1,
            gate_tau=0.9010,
            gate_scale=48.6,
            eval_pass_rate=0.67,
            hard_neg_kl=0.001,
        )
        assert c1["bin_bytes"] == 8192, f"Expected 8192B slot binary, got {c1['bin_bytes']}"

        k_hex = key_hash_hex("albatross_cfg_v4")
        for _ in range(5):
            store.record_slot_fire(k_hex, utility_obs=0.67, kl_obs=0.001)
        assert store.status_porcelain() == "", f"SQLite dirtied git status: {store.status_porcelain()!r}"
        stats = store.get_all_stats()
        assert len(stats) == 1 and stats[0]["fire_count"] == 5

        # 3. Sandbox replace + merge + bit-exact rollback
        store.create_sandbox_branch("sandbox/v2", from_ref="main")
        c2 = store.write_and_commit_slot(
            trigger_str="albatross_cfg_v4",
            policy_id="markdown_table",
            k_ref=k_ref,
            delta_h=delta_v1 * -0.5,
            gate_tau=0.9010,
            gate_scale=48.6,
            eval_pass_rate=0.80,
            hard_neg_kl=0.002,
            tag_before_replace=True,
        )
        store.merge_sandbox_to_main("sandbox/v2")
        store.rollback_to_ref(c2["prev_tag"], trigger_str="albatross_cfg_v4")
        restored, meta = store.load_slot(k_hex, device=torch.device("cpu"))
        assert meta["policy_id"] == "yaml_block"
        orig_bf16 = delta_v1.to(torch.bfloat16).float()
        assert float((restored.delta_h - orig_bf16).abs().max().item()) == 0.0

        # 4. Rejected sandbox branch
        head_before = store.head_commit()
        store.create_sandbox_branch("sandbox/bad", from_ref="main")
        rejected = False
        try:
            store.write_and_commit_slot(
                trigger_str="bad_slot",
                policy_id="bad",
                k_ref=k_ref,
                delta_h=delta_v1,
                gate_tau=0.9,
                gate_scale=48.0,
                eval_pass_rate=0.0,
                hard_neg_kl=0.90,
                enforce_gate=True,
                min_pass_rate=0.2,
                max_hard_neg_kl=0.05,
            )
        except ValueError:
            rejected = True
        assert rejected
        store.discard_sandbox_branch("sandbox/bad")
        assert store.head_commit() == head_before

        # 5. Score-based conflict resolution
        store.create_sandbox_branch("sandbox/ca", from_ref="main")
        store.write_and_commit_slot("conflict_trig", "p", k_ref, delta_v1, 0.9, 48.0, 0.9, 0.001, enforce_gate=False)
        store.create_sandbox_branch("sandbox/cb", from_ref="main")
        store.write_and_commit_slot("conflict_trig", "p", k_ref, delta_v1 * 0.2, 0.9, 48.0, 0.1, 0.04, enforce_gate=False)
        cres = store.resolve_slot_conflict_by_score("sandbox/ca", "sandbox/cb", "conflict_trig")
        assert cres["winner"] == "sandbox/ca"

        # 6. Automated native `git bisect run` across 7 commits with 1 poisoned slot at index 3
        store.create_sandbox_branch("sandbox/bisect", from_ref=basis_commit)
        good_ref = store.head_commit()
        injected_bad = None
        for idx in range(7):
            is_bad = idx == 3
            ci = store.write_and_commit_slot(
                trigger_str=f"bisect_trig_{idx}",
                policy_id="yaml_block",
                k_ref=k_ref,
                delta_h=delta_v1,
                gate_tau=-1.0 if is_bad else 0.9010,
                gate_scale=48.6,
                eval_pass_rate=0.0 if is_bad else 0.67,
                hard_neg_kl=0.50 if is_bad else 0.001,
                enforce_gate=False,
                tag_before_replace=False,
            )
            if is_bad:
                injected_bad = ci["commit"]
        bad_ref = store.head_commit()

        # Lightweight CPU bisect checker: rejects any active slot with hard_neg_kl > 0.05 or gate_tau < 0
        checker = td / "cpu_bisect_check.py"
        checker.write_text(
            "import json, sys; from pathlib import Path\n"
            "r = Path(sys.argv[1]); m = json.loads((r / 'manifest.json').read_text(encoding='utf-8'))\n"
            "for info in m.get('active_slots', {}).values():\n"
            "    meta = json.loads((r / info['meta']).read_text(encoding='utf-8'))\n"
            "    if float(meta['hard_neg_kl']) > 0.05 or float(meta['gate_tau']) < 0:\n"
            "        sys.exit(1)\n"
            "sys.exit(0)\n",
            encoding="utf-8",
        )
        bres = store.run_git_bisect(good_ref, bad_ref, [sys.executable, str(checker), str(repo_dir)])
        assert bres["first_bad_commit"] == injected_bad, f"Bisect mismatch: {bres}"
        assert bres["bisect_steps"] <= 4
        print(
            f"[PASS] memory_store CPU test: 8KB slot, SQLite untracked, rollback=0.0, "
            f"conflict resolved, git bisect exact match in {bres['bisect_steps']} steps (b_hash={b_hash})"
        )
    finally:
        shutil.rmtree(td, onerror=_rm_readonly)


def test_basis_gc_lora_and_verifiers() -> None:
    # Basis extension
    torch.manual_seed(42)
    q, _ = torch.linalg.qr(torch.randn(2048, 32), mode="reduced")
    u2, meta = extend_basis_orthogonal(q, [torch.randn(2048) for _ in range(4)], verify_bf16_roundtrip=True)
    assert u2.shape == (2048, 36)
    assert meta["orth_err_fp32"] < 1e-5 and meta["orth_err_bf16_roundtrip"] < 1e-3

    # GC policies
    recs = [
        SlotGCRecord("h0", "rare", "p", "rare_critical", 1, "2026-11-20T00:00:00+00:00", 0.67, 0.002, compute_gc_score(0.67, 0.002)),
        SlotGCRecord("h1", "n1", "p", "normal", 24, "2026-12-18T00:00:00+00:00", 0.33, 0.002, compute_gc_score(0.33, 0.002)),
        SlotGCRecord("h2", "n2", "p", "normal", 18, "2026-12-15T00:00:00+00:00", 0.33, 0.002, compute_gc_score(0.33, 0.002)),
        SlotGCRecord("h3", "n3", "p", "normal", 12, "2026-12-12T00:00:00+00:00", 0.00, 0.001, compute_gc_score(0.00, 0.001)),
        SlotGCRecord("h4", "noise1", "p", "frequent_noise", 50, "2026-12-21T23:00:00+00:00", 0.00, 0.020, compute_gc_score(0.00, 0.020)),
        SlotGCRecord("h5", "noise2", "p", "frequent_noise", 50, "2026-12-21T22:59:00+00:00", 0.00, 0.025, compute_gc_score(0.00, 0.025)),
    ]
    gc_c = compare_gc_policies(recs, capacity_k=4)
    assert gc_c["policies"]["utility"]["rare_critical_survived"] is True
    assert gc_c["policies"]["lru"]["rare_critical_survived"] is False
    assert gc_c["policies"]["lfu"]["rare_critical_survived"] is False

    # Pure-PyTorch LoRALinear
    base = nn.Linear(64, 32, bias=False).to(torch.bfloat16)
    x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    y0 = base(x).clone()
    wrap = LoRALinear(base, r=8, alpha=16.0)
    assert torch.equal(wrap(x), y0)
    wrap.lora_b.data.fill_(0.05)
    y1 = wrap(x)
    assert not torch.equal(y1, y0)
    set_lora_enabled(wrap, False)
    assert torch.equal(wrap(x), y0)
    set_lora_enabled(wrap, True)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "lora.pt"
        save_lora_checkpoint(wrap, p)
        wrap.lora_b.data.zero_()
        load_lora_checkpoint(wrap, p, torch.device("cpu"))
        assert (wrap(x).float() - y1.float()).abs().max().item() < 1e-2

    # Deterministic verifiers
    for it in RAW_P2_ITEMS:
        assert run_verifier(it["policy_id"], it["target_response"])
    for spec in OVERRIDE_V2_SPECS.values():
        assert run_verifier(spec["policy_id_v2"], spec["target_response_v2"])
        assert not run_verifier(spec["policy_id_v1"], spec["target_response_v2"])
    print("[PASS] basis_manager, gc_manager, lora_consolidator, and dataset_p2 verifiers all passed.")


if __name__ == "__main__":
    test_memory_store_git_sqlite_and_bisect()
    test_basis_gc_lora_and_verifiers()
    print("ALL CPU RELEASE UNIT TESTS PASSED!")
