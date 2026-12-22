"""Unit tests for Phase 4 modules: basis_manager, gc_manager, and pure-PyTorch LoRALinear."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from basis_manager import check_orthonormality, extend_basis_orthogonal
from gc_manager import SlotGCRecord, compare_gc_policies, compute_gc_score
from lora_consolidator import LoRALinear, load_lora_checkpoint, save_lora_checkpoint, set_lora_enabled


def test_basis_extension() -> None:
    torch.manual_seed(42)
    q_prev, _ = torch.linalg.qr(torch.randn(2048, 32), mode="reduced")
    new_vecs = [torch.randn(2048) for _ in range(4)]
    u_next, meta = extend_basis_orthogonal(q_prev, new_vecs, verify_bf16_roundtrip=True)
    assert u_next.shape == (2048, 36)
    assert meta["orth_err_fp32"] < 1e-5
    assert meta["orth_err_bf16_roundtrip"] < 1e-3
    assert check_orthonormality(u_next) < 1e-5
    print(f"[PASS] basis_manager: shape={list(u_next.shape)}, fp32_err={meta['orth_err_fp32']:.2e}, bf16_err={meta['orth_err_bf16_roundtrip']:.5f}")


def test_gc_policies() -> None:
    recs = [
        SlotGCRecord("h0", "rare_crit", "yaml", "rare_critical", 1, "2026-11-20T00:00:00+00:00", 1.0, 0.001, compute_gc_score(1.0, 0.001)),
        SlotGCRecord("h1", "norm_a", "async", "normal", 20, "2026-12-15T00:00:00+00:00", 0.67, 0.002, compute_gc_score(0.67, 0.002)),
        SlotGCRecord("h2", "norm_b", "table", "normal", 15, "2026-12-12T00:00:00+00:00", 0.67, 0.002, compute_gc_score(0.67, 0.002)),
        SlotGCRecord("h3", "norm_c", "dryrun", "normal", 10, "2026-12-10T00:00:00+00:00", 0.33, 0.001, compute_gc_score(0.33, 0.001)),
        SlotGCRecord("h4", "noise_1", "risk", "frequent_noise", 50, "2026-12-21T23:00:00+00:00", 0.0, 0.04, compute_gc_score(0.0, 0.04)),
        SlotGCRecord("h5", "noise_2", "bash", "frequent_noise", 50, "2026-12-21T22:59:00+00:00", 0.0, 0.05, compute_gc_score(0.0, 0.05)),
    ]
    comp = compare_gc_policies(recs, capacity_k=4)
    assert comp["policies"]["utility"]["rare_critical_survived"] is True
    assert comp["policies"]["utility"]["frequent_noise_retained_count"] == 0
    assert comp["policies"]["lru"]["rare_critical_survived"] is False
    assert comp["policies"]["lfu"]["rare_critical_survived"] is False
    print("[PASS] gc_manager: Utility protects rare_critical & evicts both frequent_noise; LRU & LFU both lose rare_critical.")


def test_lora_linear() -> None:
    torch.manual_seed(42)
    base = nn.Linear(64, 32, bias=False).to(torch.bfloat16)
    x = torch.randn(2, 5, 64, dtype=torch.bfloat16)
    y_base = base(x).clone()

    wrap = LoRALinear(base, r=8, alpha=16.0)
    # Zero-init B => bit-identical to base at step 0
    assert torch.equal(wrap(x), y_base)
    # Non-zero B => changes output when enabled, restores exact base when disabled
    wrap.lora_b.data.fill_(0.05)
    y_on = wrap(x)
    assert not torch.equal(y_on, y_base)
    set_lora_enabled(wrap, False)
    assert torch.equal(wrap(x), y_base)
    set_lora_enabled(wrap, True)
    # Save / load roundtrip
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "lora.pt"
        save_lora_checkpoint(wrap, p)
        wrap.lora_b.data.zero_()
        load_lora_checkpoint(wrap, p, torch.device("cpu"))
        assert (wrap(x).float() - y_on.float()).abs().max().item() < 1e-2
    print("[PASS] lora_consolidator: zero-init exact, enabled toggle exact, bf16 save/load verified.")


if __name__ == "__main__":
    test_basis_extension()
    test_gc_policies()
    test_lora_linear()
    print("ALL PHASE 4 UNIT TESTS PASSED!")
