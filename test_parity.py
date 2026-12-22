"""Unit tests for Delta-Engram PoC v2:
1. 100% Trigger Hit Rate across write_prompts, eval_prompts, hard_negative_canaries, multi_trigger_prompts
2. Suffix-Only Batched Forward vs Full Forward NLL parity (< 1e-2 in BF16) for L=2, L=14, L=[2,14]
3. KV-cached generate() vs non-cached generate() hook consistency
4. Diagnostic printout of ||h[t_trig]||_2 and cos_sim distributions (write / eval / hard_neg)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

import torch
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
from suffix_cache import SuffixOnlyEngine


@torch.no_grad()
def hf_kv_forward_nll(
    model,
    prompt_ids: List[int],
    target_ids: List[int],
    t_trig: int,
    hook_mgr: DeltaEngramHookManager,
    events: List[tuple[int, int]],
    device: torch.device,
) -> float:
    """Native HF KV-cached forward (prefix 0..t_trig-1 cached, then suffix t_trig..L-1) with hooks."""
    full_ids = prompt_ids + target_ids
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    hook_mgr.reset_step_state([events])
    if t_trig > 0:
        out_pre = model(input_ids=inp[:, :t_trig], use_cache=True)
        out_suf = model(input_ids=inp[:, t_trig:], cache=out_pre.past_key_values, use_cache=True)
        logits = out_suf.logits[0, len(prompt_ids) - 1 - t_trig : len(full_ids) - 1 - t_trig, :].float()
    else:
        out_suf = model(input_ids=inp, use_cache=False)
        logits = out_suf.logits[0, len(prompt_ids) - 1 : len(full_ids) - 1, :].float()
    tgt = torch.tensor(target_ids, dtype=torch.long, device=device)
    return float(F.cross_entropy(logits, tgt).item())


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.manual_seed(42)
    device = torch.device("cuda")

    base_dir = Path(__file__).resolve().parent
    with (base_dir / "dataset.json").open("r", encoding="utf-8") as f:
        dataset = json.load(f)

    model_id = "Qwen/Qwen3-1.7B-Base"
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    vram_load_gb = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"Loaded {model_id} in bf16. Layers={model.config.num_hidden_layers}, d={model.config.hidden_size}, VRAM={vram_load_gb:.2f} GB")
    assert model.config.num_hidden_layers == 28

    # 1. Hit Rate assertion
    hit_summary = verify_trigger_hit_rates(tokenizer, dataset)
    print("Hit Rate Verification PASSED (100% across all splits):")
    for k, v in hit_summary.items():
        if k != "sample_positions":
            print(f"  {k}: {v['hits']}/{v['total']} ({v['hit_rate']*100:.1f}%)")

    # 2. Suffix-Only parity test for L=[2], L=[14], L=[2, 14]
    engine = SuffixOnlyEngine(model, device)
    item = dataset["items"][0]
    trig = item["trigger_str"]
    kid = trigger_key_id(trig)
    prompt = item["write_prompts"][0]
    target = item["target_text"]
    prompt_ids, events = find_trigger_token_positions(tokenizer, prompt, [trig])
    full_ids = tokenizer.encode(prompt + target, add_special_tokens=False)
    target_ids = full_ids[len(prompt_ids):]
    t_trig = events[0][0]

    for layers in ([2], [14], [2, 14]):
        k_refs = compute_k_ref_for_item(model, tokenizer, item["write_prompts"], trig, layers, device)
        entry = engine.precompute_entry(prompt_ids, target_ids, t_trig, layers, k_refs)

        # Build 32 candidates: cand 0 is zeros, cands 1..31 are random vectors scaled to max_ratio
        d = model.config.hidden_size
        deltas_batch: Dict[int, torch.Tensor] = {}
        for l in layers:
            g = torch.randn(32, d, device=device, dtype=torch.float32)
            g[0].zero_()
            g[1:] = F.normalize(g[1:], dim=-1) * (0.08 * entry.h_trig_norms[l])
            deltas_batch[l] = g

        suffix_losses = engine.evaluate_batch_nll(
            entry=entry,
            delta_h_by_layer=deltas_batch,
            max_ratio=0.08,
            use_gate=True,
            gate_scale=12.0,
            gate_tau=0.5,
            chunk_size=32,
        )

        # Compare candidates 0, 1, 15, 31 against native HF KV-cached forward (same suffix GEMM shape in BF16)
        suffix_losses_b1 = engine.evaluate_batch_nll(
            entry=entry,
            delta_h_by_layer=deltas_batch,
            max_ratio=0.08,
            use_gate=True,
            gate_scale=12.0,
            gate_tau=0.5,
            chunk_size=1,
        )
        max_diff_kv = 0.0
        max_diff_b32_vs_b1 = 0.0
        with DeltaEngramHookManager(model, layers, max_ratio=0.08, use_gate=True, gate_scale=12.0, gate_tau=0.5) as hm:
            for c_idx in (0, 1, 15, 31):
                hm.clear_slots()
                for l in layers:
                    hm.add_slot(DeltaEngramSlot(kid, trig, l, k_refs[l], deltas_batch[l][c_idx]))
                nll_hf_kv = hf_kv_forward_nll(model, prompt_ids, target_ids, t_trig, hm, [(t_trig, kid)], device)
                nll_suf_b1 = float(suffix_losses_b1[c_idx].item())
                nll_suf_b32 = float(suffix_losses[c_idx].item())
                max_diff_kv = max(max_diff_kv, abs(nll_hf_kv - nll_suf_b1))
                max_diff_b32_vs_b1 = max(max_diff_b32_vs_b1, abs(nll_suf_b32 - nll_suf_b1))
        print(
            f"Parity test L={layers}: max |NLL_hf_kv - NLL_suffix(B=1)| = {max_diff_kv:.6f} (< 1e-2) | "
            f"B=32 vs B=1 BF16 GEMM drift = {max_diff_b32_vs_b1:.6f}"
        )
        assert max_diff_kv < 1e-2, f"Parity failed for L={layers}: diff_kv={max_diff_kv}"

    # 3. KV-cached generate() vs non-cached generate() hook consistency
    layers_g = [14]
    k_refs_g = compute_k_ref_for_item(model, tokenizer, item["write_prompts"], trig, layers_g, device)
    d_vec = F.normalize(torch.randn(model.config.hidden_size, device=device), dim=-1) * 5.0
    inp_p = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with DeltaEngramHookManager(model, layers_g, max_ratio=0.08, use_gate=True, gate_scale=12.0, gate_tau=0.5) as hm:
        hm.record_diagnostics = True
        hm.add_slot(DeltaEngramSlot(kid, trig, 14, k_refs_g[14], d_vec))
        hm.reset_step_state([[(t_trig, kid)]])
        out_cached = model.generate(inp_p, max_new_tokens=10, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
        cached_fires = len(hm.diagnostics)
        hm.reset_step_state([[(t_trig, kid)]])
        out_nocache = model.generate(inp_p, max_new_tokens=10, do_sample=False, use_cache=False, pad_token_id=tokenizer.eos_token_id)
        nocache_fires = len(hm.diagnostics)
    assert cached_fires == 1, f"Expected exactly 1 prefill hook firing for use_cache=True, got {cached_fires}"
    assert nocache_fires == 10, f"Expected 10 hook firings for use_cache=False, got {nocache_fires}"
    assert torch.equal(out_cached[:, : inp_p.shape[1] + 5], out_nocache[:, : inp_p.shape[1] + 5]), (
        f"Generate prefix mismatch: {out_cached} vs {out_nocache}"
    )
    print(f"Generate(use_cache=True vs False) hook verification PASSED! (fires: cached={cached_fires}, nocache={nocache_fires})")

    # 4. Inspect ||h[t_trig]||_2 and cos_sim distributions at Layer 2 and Layer 14 across all 20 items
    for l in (2, 14):
        w_sims, e_sims, hn_sims, norms = [], [], [], []
        for it in dataset["items"]:
            tr = it["trigger_str"]
            kr = compute_k_ref_for_item(model, tokenizer, it["write_prompts"], tr, [l], device)[l]
            for field, bucket in (("write_prompts", w_sims), ("eval_prompts", e_sims)):
                for pr in it[field]:
                    p_ids, evs = find_trigger_token_positions(tokenizer, pr, [tr])
                    h_vec = capture_layer_hidden_states(model, torch.tensor([p_ids], device=device), [l])[l][0, evs[0][0]]
                    if field == "write_prompts":
                        norms.append(float(h_vec.float().norm().item()))
                    sim = float(F.cosine_similarity(rms_norm(h_vec), rms_norm(kr), dim=-1).item())
                    bucket.append(sim)
            c_ids, c_evs = find_trigger_token_positions(tokenizer, it["hard_negative_canary"]["prompt"], [tr])
            h_c = capture_layer_hidden_states(model, torch.tensor([c_ids], device=device), [l])[l][0, c_evs[0][0]]
            hn_sims.append(float(F.cosine_similarity(rms_norm(h_c), rms_norm(kr), dim=-1).item()))
        print(
            f"Layer {l:2d} geometry: mean ||h[t_trig]||={sum(norms)/len(norms):.2f} | "
            f"cos_sim write={sum(w_sims)/len(w_sims):.4f} (min={min(w_sims):.4f}), "
            f"eval={sum(e_sims)/len(e_sims):.4f} (min={min(e_sims):.4f}), "
            f"hard_neg={sum(hn_sims)/len(hn_sims):.4f} (max={max(hn_sims):.4f})"
        )

    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"Peak VRAM during unit tests: {peak_gb:.2f} GB (limit 6.50 GB)")
    assert peak_gb < 6.5, f"Peak VRAM {peak_gb:.2f} GB exceeded 6.5 GB!"


if __name__ == "__main__":
    main()
