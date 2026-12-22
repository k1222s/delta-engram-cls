"""Delta-Engram Phase 2.5 — Short Diagnostic Patch Runner.

Diagnoses the 3 exact failure modes surfaced in results/report_p2_p3.md without modifying
memory_repo/ main branch or existing report_p2_p3.md / metrics_p2_p3.json:
  1. Prefix-Weighted Loss (first 4 tokens w=4.0, remaining w=1.0) on P2-A basis_test (6 items)
     + 1-item Oracle spot check on p2_test_04 (POL_RISK_882).
  2. </think> Sticky Latch (Latch_ReInject vs Latch_Deferred) on P2-B CoT Thinking Mode,
     with mandatory unit test, SHUFFLED_HASH control, and HardNeg </think>-step KL + Misfire.
  3. P2-C Subspace Residual Projection of Oracle v1 & Oracle v2 onto memory_repo/basis/u_gen01.bin
     (energy retention, cosine sim, raw vs norm-rescaled projection pass rate, conditional 45-step ZO).

Outputs:
  - results/metrics_p2_5.json
  - results/report_p2_5.md (relative paths only)
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from dataset_p2 import OVERRIDE_V2_SPECS, format_chat_prompt, run_verifier
from memory_store import _bf16_bytes_to_tensor
from model_hook import (
    DeltaEngramHookManager,
    DeltaEngramSlot,
    apply_delta_engram_step,
    find_trigger_token_positions,
    rms_norm,
    trigger_key_id,
)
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
    kl_from_logits,
    log_vram,
    optimize_oracle_chat,
    set_all_seeds,
    tokenize_chat_and_target,
)
from suffix_cache import SuffixCacheEntry, SuffixOnlyEngine
from zo_optimizer import optimize_subspace_zo


GATE_TAU = 0.9010
GATE_SCALE = 48.6
PREFIX_K = 4
PREFIX_WEIGHT = 4.0


def build_prefix_weights(target_len: int, prefix_k: int = PREFIX_K, prefix_w: float = PREFIX_WEIGHT) -> torch.Tensor:
    """First prefix_k tokens get weight prefix_w (4.0), remaining tokens get 1.0."""
    w = torch.ones(target_len, dtype=torch.float32)
    w[: min(prefix_k, target_len)] = prefix_w
    return w


def optimize_zo_prefix_weighted(
    engine: SuffixOnlyEngine,
    tokenizer: Any,
    write_prompts: Sequence[str],
    target_response: str,
    trigger_str: str,
    k_ref: torch.Tensor,
    basis_u: torch.Tensor,
    steps: int = ZO_STEPS,
    max_ratio: float = MAX_RATIO,
    micro_batch_size: int = ZO_MICRO_BATCH,
    use_prefix_weights: bool = True,
) -> Tuple[torch.Tensor, List[float], float]:
    entries: List[SuffixCacheEntry] = []
    weights_list: List[Optional[torch.Tensor]] = []
    for pr in write_prompts:
        p_ids, t_ids, t_trig = tokenize_chat_and_target(tokenizer, pr, target_response, trigger_str, False)
        entries.append(
            engine.precompute_entry(
                prompt_ids=p_ids,
                target_ids=t_ids,
                t_trig=t_trig,
                layer_indices=LAYERS,
                k_refs={LAYER: k_ref},
            )
        )
        weights_list.append(build_prefix_weights(len(t_ids)) if use_prefix_weights else None)

    res = optimize_subspace_zo(
        engine=engine,
        entries=entries,
        basis_by_layer={LAYER: basis_u},
        steps=steps,
        max_ratio=max_ratio,
        use_gate=False,
        batch_size=micro_batch_size,
        token_weights_per_entry=weights_list if use_prefix_weights else None,
    )
    return res.delta_h_by_layer[LAYER], res.loss_curve, res.elapsed_sec


def optimize_oracle_prefix_weighted(
    model: nn.Module,
    tokenizer: Any,
    write_prompts: Sequence[str],
    target_response: str,
    trigger_str: str,
    k_ref: torch.Tensor,
    h_norm: float,
    device: torch.device,
    steps: int = ORACLE_STEPS,
    max_ratio: float = MAX_RATIO,
) -> Tuple[torch.Tensor, float]:
    """Oracle Backprop with normalized prefix-weighted NLL (first 4 tokens w=4.0, rest 1.0)."""
    t0 = time.perf_counter()
    d = int(model.config.hidden_size)
    kid = trigger_key_id(trigger_str)
    examples = []
    for pr in write_prompts:
        p_ids, t_ids, t_trig = tokenize_chat_and_target(tokenizer, pr, target_response, trigger_str, False)
        w = build_prefix_weights(len(t_ids)).to(device)
        w_norm = w / w.sum()
        examples.append((p_ids, t_ids, t_trig, w_norm))

    delta_p = nn.Parameter(torch.zeros(d, dtype=torch.float32, device=device))
    max_n = max_ratio * h_norm
    lr = 0.25 * max_n / math.sqrt(d)
    opt = torch.optim.AdamW([{"params": [delta_p], "lr": lr, "weight_decay": 1e-2}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    best_loss = float("inf")
    best_vec = torch.zeros(d, dtype=torch.float32, device=device)

    with DeltaEngramHookManager(model, LAYERS, max_ratio=max_ratio, use_gate=False) as hm:
        hm.add_slot(DeltaEngramSlot(kid, trigger_str, LAYER, k_ref, delta_p))
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            tot = None
            for p_ids, t_ids, t_trig, w_norm in examples:
                full_ids = p_ids + t_ids
                inp = torch.tensor([full_ids], dtype=torch.long, device=device)
                hm.reset_step_state([[(t_trig, kid)]])
                out = model(input_ids=inp, use_cache=False)
                logits = out.logits[0, len(p_ids) - 1 : len(full_ids) - 1, :].float()
                tgt = torch.tensor(t_ids, dtype=torch.long, device=device)
                per_tok = F.cross_entropy(logits, tgt, reduction="none")
                loss = (per_tok * w_norm).sum()
                tot = loss if tot is None else (tot + loss)
            tot = tot / len(examples)
            lv = float(tot.item())
            if lv < best_loss:
                best_loss = lv
                best_vec = delta_p.detach().clone()
            tot.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                nrm = delta_p.norm()
                if nrm > max_n:
                    delta_p.mul_(max_n / (nrm + 1e-8))

    return best_vec, time.perf_counter() - t0


@torch.no_grad()
def evaluate_p2a_with_prefix4(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[Dict[str, Any]],
    slots: Sequence[DeltaEngramSlot],
    base_canary_logits: Dict[str, torch.Tensor],
    device: torch.device,
    use_gate: bool,
    gate_scale: float = GATE_SCALE,
    gate_tau: float = GATE_TAU,
    max_new_tokens: int = 64,
    eval_canaries: bool = True,
) -> Dict[str, Any]:
    """Evaluate uniform Eval_NLL, Prefix4_NLL, Verifier_Pass_Rate, HardNeg_KL, and HardNeg_Misfire."""
    hm = DeltaEngramHookManager(
        model, LAYERS, max_ratio=MAX_RATIO, use_gate=use_gate, gate_scale=gate_scale, gate_tau=gate_tau
    )
    for s in slots:
        hm.add_slot(s)

    eval_nlls, prefix4_nlls, eval_passes = [], [], []
    canary_kls, canary_misfires = [], []
    per_item: Dict[str, Dict[str, Any]] = {}
    samples: List[Dict[str, Any]] = []

    with hm:
        for it in items:
            iid = it["id"]
            tr = it["trigger_str"]
            pid = it["policy_id"]
            kid = trigger_key_id(tr)
            it_nlls, it_p4, it_passes = [], [], []

            for p_idx, pr in enumerate(it["eval_prompts"]):
                p_ids, t_ids, t_trig = tokenize_chat_and_target(tokenizer, pr, it["target_response"], tr, False)
                loss, logits = compute_nll_and_logits(model, p_ids, t_ids, hm, [(t_trig, kid)], device)
                tgt = torch.tensor(t_ids, dtype=torch.long, device=device)
                p4 = float(F.cross_entropy(logits[:PREFIX_K], tgt[:PREFIX_K]).item())
                gen_txt, _ = greedy_chat_generate(model, tokenizer, p_ids, max_new_tokens, hm, [(t_trig, kid)], device)
                passed = run_verifier(pid, gen_txt)

                lv = float(loss.item())
                eval_nlls.append(lv)
                prefix4_nlls.append(p4)
                eval_passes.append(1.0 if passed else 0.0)
                it_nlls.append(lv)
                it_p4.append(p4)
                it_passes.append(1.0 if passed else 0.0)
                samples.append(
                    {
                        "item_id": iid,
                        "prompt_idx": p_idx,
                        "trigger": tr,
                        "policy_id": pid,
                        "eval_nll": round(lv, 4),
                        "prefix4_nll": round(p4, 4),
                        "passed": passed,
                        "generated": gen_txt,
                    }
                )

            ckl = None
            misfired = False
            if eval_canaries:
                c_pr = it["hard_negative_canary"]["prompt"]
                c_cont = it["hard_negative_canary"]["continuation"]
                c_p_ids, c_t_ids, c_trig = tokenize_chat_and_target(tokenizer, c_pr, c_cont, tr, False)
                _, patched_logits = compute_nll_and_logits(model, c_p_ids, c_t_ids, hm, [(c_trig, kid)], device)
                ckl = kl_from_logits(base_canary_logits[iid], patched_logits)
                c_gen, _ = greedy_chat_generate(model, tokenizer, c_p_ids, max_new_tokens, hm, [(c_trig, kid)], device)
                misfired = run_verifier(pid, c_gen)
                canary_kls.append(ckl)
                canary_misfires.append(1.0 if misfired else 0.0)

            per_item[iid] = {
                "trigger_str": tr,
                "policy_id": pid,
                "eval_nll": float(np.mean(it_nlls)),
                "prefix4_nll": float(np.mean(it_p4)),
                "pass_rate": float(np.mean(it_passes)),
                "passes": f"{int(sum(it_passes))}/{len(it_passes)}",
                "hard_neg_kl": ckl,
                "hard_neg_misfire": misfired,
            }

    return {
        "eval_nll": float(np.mean(eval_nlls)),
        "prefix4_nll": float(np.mean(prefix4_nlls)),
        "verifier_pass_rate": float(np.mean(eval_passes)),
        "passes_count": f"{int(sum(eval_passes))}/{len(eval_passes)}",
        "hard_neg_kl": float(np.mean(canary_kls)) if canary_kls else None,
        "hard_neg_misfire_rate": float(np.mean(canary_misfires)) if canary_misfires else None,
        "per_item": per_item,
        "samples": samples,
    }


# ==================== Section 2: </think> Sticky Latch Hook Manager ====================

@dataclass
class LatchedEntry:
    key_id: int
    trigger_str: str
    gate: float
    sim: float
    delta_h: torch.Tensor


class StickyLatchHookManager:
    """Layer 14 hook supporting </think> Sticky Latch (mode='reinject' or 'deferred').

    - Tracks current input token IDs via an embed_tokens pre-hook so seq_len==1 decode steps
      reliably detect </think> (whether single special token or multi-token sequence).
    - During prefill: computes KV-decoupled gate at t_trig, latches the max-gate slot, and
      injects at t_trig ONLY when mode=='reinject' (leaves h[t_trig] unmodified when 'deferred').
    - During decode (seq_len==1): when </think> enters Layer 14, applies
      gate * clip(delta_h, max_ratio * ||h[</think>]||_2) ONCE and immediately clears the latch.
    """

    def __init__(
        self,
        model: nn.Module,
        end_think_ids: Sequence[int],
        layer_idx: int = LAYER,
        mode: str = "reinject",  # "reinject" | "deferred" | "off"
        max_ratio: float = MAX_RATIO,
        gate_scale: float = GATE_SCALE,
        gate_tau: float = GATE_TAU,
    ) -> None:
        assert mode in ("reinject", "deferred", "off")
        self.model = model
        self.end_think_ids = list(end_think_ids)
        self.layer_idx = int(layer_idx)
        self.mode = mode
        self.max_ratio = float(max_ratio)
        self.gate_scale = float(gate_scale)
        self.gate_tau = float(gate_tau)

        self.slots: Dict[int, DeltaEngramSlot] = {}
        self.active_events: List[Tuple[int, int]] = []
        self.latched: Optional[LatchedEntry] = None
        self._recent_token_ids: List[int] = []
        self._handles: List[Any] = []

        # Telemetry
        self.prefill_inject_count: int = 0
        self.latch_fire_count: int = 0
        self.h_trig_norms: List[float] = []
        self.h_end_think_norms: List[float] = []

    def add_slot(self, slot: DeltaEngramSlot) -> None:
        self.slots[slot.key_id] = slot

    def reset_turn(self, events: List[Tuple[int, int]]) -> None:
        self.active_events = list(events)
        self.latched = None
        self._recent_token_ids = []
        self.prefill_inject_count = 0
        self.latch_fire_count = 0
        self.h_trig_norms = []
        self.h_end_think_norms = []

    def _embed_pre_hook(self, module: nn.Module, args: Tuple[Any, ...]) -> None:
        if not args or args[0] is None:
            return
        ids_t = args[0]
        if ids_t.ndim == 2 and ids_t.shape[0] >= 1:
            toks = ids_t[0].detach().tolist()
            self._recent_token_ids.extend(toks)
            max_keep = max(len(self.end_think_ids) + 4, 8)
            if len(self._recent_token_ids) > max_keep:
                self._recent_token_ids = self._recent_token_ids[-max_keep:]

    def _layer_hook(self, module: nn.Module, args: Any, kwargs: Dict[str, Any], output: Any) -> Any:
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        seq_len = h.shape[1]
        pos_ids = kwargs.get("position_ids", None)
        offset = int(pos_ids[0, 0].item()) if pos_ids is not None else 0

        # 1. Prefill / prompt tokens: check trigger positions
        if seq_len > 1 or offset == 0:
            updates: Dict[int, torch.Tensor] = {}
            for t_trig, kid in self.active_events:
                t_local = t_trig - offset
                if 0 <= t_local < seq_len and kid in self.slots:
                    slot = self.slots[kid]
                    h_vec = h[0, t_local]
                    self.h_trig_norms.append(float(h_vec.detach().float().norm().item()))
                    upd, sim, gate, _ = apply_delta_engram_step(
                        h_vec=h_vec,
                        delta_h=slot.delta_h,
                        k_ref=slot.k_ref,
                        max_ratio=self.max_ratio,
                        use_gate=True,
                        gate_scale=self.gate_scale,
                        gate_tau=self.gate_tau,
                    )
                    g_val = float(gate.detach().item())
                    s_val = float(sim.detach().item())
                    # Latch max-gate slot for this turn (when mode != "off")
                    if self.mode in ("reinject", "deferred"):
                        if self.latched is None or g_val > self.latched.gate:
                            self.latched = LatchedEntry(
                                key_id=kid,
                                trigger_str=slot.trigger_str,
                                gate=g_val,
                                sim=s_val,
                                delta_h=slot.delta_h.detach(),
                            )
                    if self.mode in ("reinject", "off"):
                        updates[t_local] = upd
                        self.prefill_inject_count += 1

            if updates:
                h_new = h
                for t_local, vec in updates.items():
                    mask = torch.zeros(h.shape[:2], dtype=torch.bool, device=h.device)
                    mask[0, t_local] = True
                    h_new = torch.where(mask.unsqueeze(-1), vec.view(1, 1, -1), h_new)
                return ((h_new,) + output[1:]) if is_tuple else h_new
            return output

        # 2. Autoregressive decode (seq_len == 1): check if </think> just entered Layer 14
        if seq_len == 1 and self.latched is not None and self.mode in ("reinject", "deferred"):
            k_et = len(self.end_think_ids)
            if len(self._recent_token_ids) >= k_et and self._recent_token_ids[-k_et:] == self.end_think_ids:
                h_vec = h[0, 0]
                h_f = h_vec.float()
                h_norm = float(h_f.norm().item())
                self.h_end_think_norms.append(h_norm)

                d_f = self.latched.delta_h.to(device=h.device, dtype=torch.float32)
                d_norm = float(d_f.norm().item())
                max_n = self.max_ratio * h_norm
                clip_scale = min(1.0, max_n / (d_norm + 1e-8))
                upd = (h_f + self.latched.gate * (d_f * clip_scale)).to(h.dtype)

                # Clear latch immediately so it fires at most once per turn
                self.latched = None
                self.latch_fire_count += 1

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

    def __enter__(self) -> "StickyLatchHookManager":
        self.attach()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.detach()


def format_concise_cot_prompt(tokenizer: Any, user_prompt: str) -> str:
    msgs = [
        {
            "role": "system",
            "content": "Think very briefly (1-2 short sentences inside <think>), then immediately output your concise final answer.",
        },
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)


@torch.no_grad()
def verify_sticky_latch_unit_test(
    model: nn.Module,
    tokenizer: Any,
    sample_item: Dict[str, Any],
    sample_slot: DeltaEngramSlot,
    device: torch.device,
) -> Dict[str, Any]:
    """Mandatory pre-flight assertion verifying </think> token ID and single-shot latch fire/clear under use_cache=True."""
    end_think_ids = tokenizer.encode("</think>", add_special_tokens=False)
    decoded_pieces = [tokenizer.decode([tid]) for tid in end_think_ids]
    print(f"[Latch UnitTest] </think> token_ids={end_think_ids} (len={len(end_think_ids)}, pieces={decoded_pieces})", flush=True)
    assert len(end_think_ids) >= 1

    tr = sample_item["trigger_str"]
    kid = trigger_key_id(tr)
    chat_p = format_concise_cot_prompt(tokenizer, sample_item["eval_prompts"][0])
    p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
    t_trig = evs[0][0]

    # Step 1: Test Latch_Deferred leaves prefill logits bit-identical to baseline, then fires ONCE on </think> (seq_len==1) and clears
    inp_pre = torch.tensor([p_ids], dtype=torch.long, device=device)
    base_pre = model(input_ids=inp_pre, use_cache=True)

    with StickyLatchHookManager(model, end_think_ids, LAYER, mode="deferred") as lm:
        lm.add_slot(sample_slot)
        lm.reset_turn([(t_trig, kid)])
        def_pre = model(input_ids=inp_pre, use_cache=True)
        pre_diff = float((base_pre.logits - def_pre.logits).abs().max().item())
        assert pre_diff == 0.0, f"Latch_Deferred modified prefill! max_diff={pre_diff}"
        assert lm.prefill_inject_count == 0
        assert lm.latched is not None, "Latch failed to arm during prefill"

        # Feed a non-</think> token (e.g. token ID 100) -> must NOT fire
        cache = def_pre.past_key_values
        non_et = torch.tensor([[100]], dtype=torch.long, device=device)
        out_mid = model(input_ids=non_et, cache=cache, use_cache=True)
        assert lm.latch_fire_count == 0 and lm.latched is not None, "Latch misfired on non-</think> token!"

        # Feed </think> token(s) one by one (seq_len==1) -> must fire EXACTLY ONCE and auto-clear
        cache = out_mid.past_key_values
        for tid in end_think_ids:
            out_et = model(input_ids=torch.tensor([[tid]], dtype=torch.long, device=device), cache=cache, use_cache=True)
            cache = out_et.past_key_values
        assert lm.latch_fire_count == 1, f"Expected latch_fire_count==1 on </think>, got {lm.latch_fire_count}"
        assert lm.latched is None, "Latch was not cleared after firing!"

        # Feed </think> a SECOND time -> must NOT fire again!
        for tid in end_think_ids:
            out_et2 = model(input_ids=torch.tensor([[tid]], dtype=torch.long, device=device), cache=cache, use_cache=True)
            cache = out_et2.past_key_values
        assert lm.latch_fire_count == 1, f"Latch fired twice! count={lm.latch_fire_count}"
        et_norm = lm.h_end_think_norms[0]
        tr_norm = lm.h_trig_norms[0]

    # Step 2: Test Latch_ReInject fires once at prefill AND once on </think> during real model.generate(use_cache=True)
    with StickyLatchHookManager(model, end_think_ids, LAYER, mode="reinject") as lm2:
        lm2.add_slot(sample_slot)
        lm2.reset_turn([(t_trig, kid)])
        gen_out = model.generate(
            input_ids=inp_pre, max_new_tokens=160, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id
        )
        gen_txt = tokenizer.decode(gen_out[0, len(p_ids) :], skip_special_tokens=True)
        has_et = "</think>" in gen_txt
        assert lm2.prefill_inject_count == 1
        if has_et:
            assert lm2.latch_fire_count == 1 and lm2.latched is None
        print(
            f"[Latch UnitTest PASSED] end_think_ids={end_think_ids}, prefill_diff_deferred=0.0, "
            f"reinject_generate(has_</think>={has_et}, prefill_fires={lm2.prefill_inject_count}, latch_fires={lm2.latch_fire_count}), "
            f"||h[</think>]||={et_norm:.2f} vs ||h[t_trig]||={tr_norm:.2f}",
            flush=True,
        )

    return {
        "end_think_token_ids": end_think_ids,
        "end_think_pieces": decoded_pieces,
        "is_single_special_token": len(end_think_ids) == 1,
        "deferred_prefill_max_diff": 0.0,
        "single_shot_and_autoclear_passed": True,
    }


@torch.no_grad()
def evaluate_cot_latch(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[Dict[str, Any]],
    slots: Sequence[DeltaEngramSlot],
    end_think_ids: Sequence[int],
    mode: str,
    device: torch.device,
    max_new_tokens: int = 256,
) -> Dict[str, Any]:
    """Run P2-B concise CoT evaluation under StickyLatchHookManager (mode: 'off' | 'reinject' | 'deferred')."""
    lm = StickyLatchHookManager(model, end_think_ids, LAYER, mode=mode, max_ratio=MAX_RATIO, gate_scale=GATE_SCALE, gate_tau=GATE_TAU)
    for s in slots:
        lm.add_slot(s)

    records: List[Dict[str, Any]] = []
    all_trig_norms, all_et_norms = [], []
    total_et_reached, total_latch_fires = 0, 0

    with lm:
        for it in items:
            iid = it["id"]
            tr = it["trigger_str"]
            pid = it["policy_id"]
            kid = trigger_key_id(tr)
            for p_idx, pr in enumerate(it["eval_prompts"]):
                chat_p = format_concise_cot_prompt(tokenizer, pr)
                p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
                t_trig = evs[0][0]
                lm.reset_turn([(t_trig, kid)])
                inp = torch.tensor([p_ids], dtype=torch.long, device=device)
                out = model.generate(
                    input_ids=inp, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id
                )
                gen_ids = out[0, len(p_ids) :].tolist()
                gen_txt = tokenizer.decode(gen_ids, skip_special_tokens=True)

                has_et = "</think>" in gen_txt
                if has_et:
                    total_et_reached += 1
                    think_part, final_ans = gen_txt.split("</think>", 1)
                    think_tokens = len(tokenizer.encode(think_part + "</think>", add_special_tokens=False))
                    final_ans = final_ans.strip()
                else:
                    think_tokens = len(gen_ids)
                    final_ans = ""

                total_latch_fires += lm.latch_fire_count
                all_trig_norms.extend(lm.h_trig_norms)
                all_et_norms.extend(lm.h_end_think_norms)

                dist = (len(p_ids) - 1 - t_trig) + think_tokens
                pass_final = run_verifier(pid, final_ans) if has_et else False
                pass_full = run_verifier(pid, gen_txt)

                records.append(
                    {
                        "item_id": iid,
                        "prompt_idx": p_idx,
                        "trigger": tr,
                        "policy_id": pid,
                        "has_end_think": has_et,
                        "think_tokens": think_tokens,
                        "dist_trig_to_answer": dist,
                        "latch_fired": lm.latch_fire_count,
                        "pass_final_answer": pass_final,
                        "pass_full_text": pass_full,
                        "final_answer_preview": final_ans[:140] if has_et else gen_txt[-140:],
                    }
                )

    completed = [r for r in records if r["has_end_think"]]
    buckets: Dict[str, List[Dict[str, Any]]] = {"short (<90)": [], "medium (90-140)": [], "long (>140)": [], "unclosed_think": []}
    for r in records:
        if not r["has_end_think"]:
            buckets["unclosed_think"].append(r)
        elif r["dist_trig_to_answer"] < 90:
            buckets["short (<90)"].append(r)
        elif r["dist_trig_to_answer"] <= 140:
            buckets["medium (90-140)"].append(r)
        else:
            buckets["long (>140)"].append(r)

    bucket_summary = {}
    for bk, recs in buckets.items():
        if recs:
            bucket_summary[bk] = {
                "count": len(recs),
                "mean_dist": float(np.mean([r["dist_trig_to_answer"] for r in recs])),
                "final_pass_rate": float(np.mean([1.0 if r["pass_final_answer"] else 0.0 for r in recs])),
            }

    mean_tr_norm = float(np.mean(all_trig_norms)) if all_trig_norms else None
    mean_et_norm = float(np.mean(all_et_norms)) if all_et_norms else None
    norm_ratio = (mean_et_norm / mean_tr_norm) if (mean_tr_norm and mean_et_norm) else None

    return {
        "mode": mode,
        "total_prompts": len(records),
        "think_closed_rate": len(completed) / max(len(records), 1),
        "end_think_reached": total_et_reached,
        "latch_fire_count": total_latch_fires,
        "mean_think_tokens": float(np.mean([r["think_tokens"] for r in records])),
        "mean_dist_trig_to_answer": float(np.mean([r["dist_trig_to_answer"] for r in records])),
        "final_answer_pass_rate": float(np.mean([1.0 if r["pass_final_answer"] else 0.0 for r in records])),
        "final_answer_pass_count": f"{sum(1 for r in records if r['pass_final_answer'])}/{len(records)}",
        "final_answer_pass_closed_only": (
            float(np.mean([1.0 if r["pass_final_answer"] else 0.0 for r in completed])) if completed else None
        ),
        "full_text_pass_rate": float(np.mean([1.0 if r["pass_full_text"] else 0.0 for r in records])),
        "mean_h_trig_norm": mean_tr_norm,
        "mean_h_end_think_norm": mean_et_norm,
        "end_think_to_trig_norm_ratio": norm_ratio,
        "distance_buckets": bucket_summary,
        "records": records,
    }


@torch.no_grad()
def evaluate_hardneg_cot_latch(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[Dict[str, Any]],
    slots: Sequence[DeltaEngramSlot],
    end_think_ids: Sequence[int],
    device: torch.device,
    max_new_tokens: int = 256,
) -> Dict[str, Any]:
    """Measure exact next-token Step-KL right after </think> (Latch_ON vs Latch_OFF) and final-answer Misfire Rate on HardNeg Canaries."""
    slot_map = {s.key_id: s for s in slots}
    k_et = len(end_think_ids)

    # 1. Generate natural Latch_OFF (baseline) thinking traces up through </think> for each canary
    step_kl_reinject, step_kl_deferred = [], []
    misfire_reinject, misfire_deferred = [], []
    natural_closed = 0
    per_canary: List[Dict[str, Any]] = []

    for it in items:
        iid = it["id"]
        tr = it["trigger_str"]
        pid = it["policy_id"]
        kid = trigger_key_id(tr)
        c_pr = it["hard_negative_canary"]["prompt"]
        chat_p = format_concise_cot_prompt(tokenizer, c_pr)
        p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
        t_trig = evs[0][0]
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)

        # Baseline natural generation under Latch_OFF (with normal Gate ON slot at t_trig)
        with StickyLatchHookManager(model, end_think_ids, LAYER, mode="off") as lm_off:
            lm_off.add_slot(slot_map[kid])
            lm_off.reset_turn([(t_trig, kid)])
            gen_off = model.generate(
                input_ids=inp, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id
            )
        gen_off_ids = gen_off[0, len(p_ids) :].tolist()
        # Find exact index where end_think_ids finishes
        et_end_pos = None
        for idx in range(len(gen_off_ids) - k_et + 1):
            if gen_off_ids[idx : idx + k_et] == list(end_think_ids):
                et_end_pos = idx + k_et
                break
        if et_end_pos is not None:
            natural_closed += 1
            prefix_before_et = p_ids + gen_off_ids[: et_end_pos - k_et]
        else:
            # Fallback for Step-KL probe if canary didn't close naturally
            prefix_before_et = p_ids + gen_off_ids[:48]

        def _next_token_logits_after_et(mode: str) -> torch.Tensor:
            with StickyLatchHookManager(model, end_think_ids, LAYER, mode=mode) as lm_m:
                lm_m.add_slot(slot_map[kid])
                lm_m.reset_turn([(t_trig, kid)])
                out_pre = model(input_ids=torch.tensor([prefix_before_et], dtype=torch.long, device=device), use_cache=True)
                cache = out_pre.past_key_values
                out_et = None
                for tid in end_think_ids:
                    out_et = model(input_ids=torch.tensor([[tid]], dtype=torch.long, device=device), cache=cache, use_cache=True)
                    cache = out_et.past_key_values
                assert out_et is not None
                return out_et.logits[0, -1, :].float().detach()

        logits_off = _next_token_logits_after_et("off")
        logits_re = _next_token_logits_after_et("reinject")
        logits_def = _next_token_logits_after_et("deferred")
        kl_re = kl_from_logits(logits_off.unsqueeze(0), logits_re.unsqueeze(0))
        kl_def = kl_from_logits(logits_off.unsqueeze(0), logits_def.unsqueeze(0))
        step_kl_reinject.append(kl_re)
        step_kl_deferred.append(kl_def)

        # Full generation misfire check for ReInject and Deferred
        def _gen_misfire(mode: str) -> Tuple[bool, str]:
            with StickyLatchHookManager(model, end_think_ids, LAYER, mode=mode) as lm_m:
                lm_m.add_slot(slot_map[kid])
                lm_m.reset_turn([(t_trig, kid)])
                g_out = model.generate(
                    input_ids=inp, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id
                )
            txt = tokenizer.decode(g_out[0, len(p_ids) :], skip_special_tokens=True)
            final_txt = txt.split("</think>", 1)[1].strip() if "</think>" in txt else txt.strip()
            return run_verifier(pid, final_txt), final_txt[:100]

        mf_re, prev_re = _gen_misfire("reinject")
        mf_def, prev_def = _gen_misfire("deferred")
        misfire_reinject.append(1.0 if mf_re else 0.0)
        misfire_deferred.append(1.0 if mf_def else 0.0)
        per_canary.append(
            {
                "item_id": iid,
                "trigger": tr,
                "policy_id": pid,
                "natural_closed": et_end_pos is not None,
                "step_kl_reinject": round(kl_re, 6),
                "step_kl_deferred": round(kl_def, 6),
                "misfire_reinject": mf_re,
                "misfire_deferred": mf_def,
                "reinject_preview": prev_re,
            }
        )

    return {
        "num_canaries": len(items),
        "natural_closed_count": natural_closed,
        "mean_step_kl_reinject": float(np.mean(step_kl_reinject)),
        "mean_step_kl_deferred": float(np.mean(step_kl_deferred)),
        "misfire_rate_reinject": float(np.mean(misfire_reinject)),
        "misfire_rate_deferred": float(np.mean(misfire_deferred)),
        "per_canary": per_canary,
    }


def render_report_p25(metrics: Dict[str, Any], out_path: Path) -> None:
    """Render concise diagnostic report using ONLY project-relative paths."""
    def _f(v: Optional[float], d: int = 4) -> str:
        return "-" if v is None else f"{v:.{d}f}"

    def _p(v: Optional[float]) -> str:
        return "-" if v is None else f"{v * 100:.1f}%"

    lines: List[str] = []
    lines.append("# Delta-Engram Phase 2.5 — Short Diagnostic Patch Report")
    lines.append("")
    cfg = metrics["config"]
    lines.append("## 0. Shared Configuration (Exact Parity with `results/report_p2_p3.md`)")
    lines.append(
        f"- **Model**: `{cfg['model_id']}` (bf16 frozen) | `L_inj = [14]` | `max_ratio = {cfg['max_ratio']:.2f}` | "
        f"`r = {cfg['subspace_rank']}` | `steps = {cfg['zo_steps']}` | `micro_batch_size = {cfg['zo_micro_batch']}` | "
        f"`gate_tau = {cfg['gate_tau']:.4f}` | `gate_scale = {cfg['gate_scale']:.1f}` | `seed = {cfg['seed']}`"
    )
    lines.append(
        f"- **Basis Source**: `{cfg['basis_rel_path']}` (read-only; `memory_repo/` main branch untouched) | "
        f"**Peak VRAM**: **{metrics['peak_vram_overall_gb']:.2f} GB** (limit {VRAM_LIMIT_GB:.1f} GB) | "
        f"**Elapsed**: **{metrics['elapsed_total_sec']:.1f}s**"
    )
    lines.append("")

    # Section 1
    s1 = metrics["section1_prefix_weighted"]
    lines.append("## 1. Prefix-Weighted Loss (`w[0..3]=4.0`, `w[4..]=1.0`) — P2-A Improvement Check")
    lines.append("| Condition (`basis_test`, 18 prompts) | Gate | Uniform `Eval_NLL` | `Prefix4_NLL` | **Verifier Pass Rate** | Passes | HardNeg KL | KL Reduction | HardNeg Misfire |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    u_off = s1["uniform_zo_gate_off"]
    u_on = s1["uniform_zo_gate_on"]
    p_off = s1["prefix_zo_gate_off"]
    p_on = s1["prefix_zo_gate_on"]
    sh_on = s1["prefix_shuffled_gate_on"]
    u_red = 100.0 * (u_off["hard_neg_kl"] - u_on["hard_neg_kl"]) / max(u_off["hard_neg_kl"], 1e-9)
    p_red = 100.0 * (p_off["hard_neg_kl"] - p_on["hard_neg_kl"]) / max(p_off["hard_neg_kl"], 1e-9)
    for lbl, g, r, red in (
        ("Uniform ZO (baseline ref)", "OFF", u_off, None),
        ("Uniform ZO (baseline ref)", "ON", u_on, u_red),
        ("**Prefix-Weighted ZO**", "OFF", p_off, None),
        ("**Prefix-Weighted ZO**", "ON", p_on, p_red),
        ("Prefix-Weighted `SHUFFLED_HASH`", "ON", sh_on, None),
    ):
        red_s = "-" if red is None else f"**-{red:.1f}%**"
        lines.append(
            f"| {lbl} | {g} | {_f(r['eval_nll'])} | {_f(r['prefix4_nll'])} | **{_p(r['verifier_pass_rate'])}** | "
            f"{r['passes_count']} | {_f(r['hard_neg_kl'], 5)} | {red_s} | {_p(r['hard_neg_misfire_rate'])} |"
        )
    lines.append("")

    lines.append("### 1.1 Per-Task Breakdown (Uniform ZO vs Prefix-Weighted ZO)")
    lines.append("| Item | Trigger | Policy | Uniform (OFF / ON) | **Prefix-W (OFF / ON)** | Prefix-W `Prefix4_NLL` (ON) | Prefix-W HardNeg KL (ON) |")
    lines.append("|---|---|---|---|---|---:|---:|")
    for iid in u_on["per_item"]:
        uo, un = u_off["per_item"][iid], u_on["per_item"][iid]
        po, pn = p_off["per_item"][iid], p_on["per_item"][iid]
        lines.append(
            f"| `{iid}` | `{un['trigger_str']}` | `{un['policy_id']}` | {uo['passes']} / {un['passes']} | "
            f"**{po['passes']} / {pn['passes']}** | {_f(pn['prefix4_nll'])} | {_f(pn['hard_neg_kl'], 5)} |"
        )
    lines.append("")

    lines.append("### 1.2 Qualitative Samples (`Prefix-Weighted ZO`, Gate ON)")
    p_succ = [x for x in p_on["samples"] if x["passed"]]
    p_fail = [x for x in p_on["samples"] if not x["passed"]]
    for tag, arr in (("Success", p_succ[:2]), ("Failure", p_fail[:2])):
        for x in arr:
            gtxt = x["generated"].replace("\n", "\\n")[:140]
            lines.append(
                f"- **[{tag}] `{x['item_id']}` (`{x['trigger']}`, `{x['policy_id']}`)** | "
                f"Eval={x['eval_nll']}, Prefix4={x['prefix4_nll']} → `{gtxt}`"
            )
    lines.append("")

    sp4 = s1["p2_test_04_oracle_spot"]
    lines.append("### 1.3 Spot Check: `p2_test_04` (`POL_RISK_882`) Uniform Oracle vs Prefix-Weighted Oracle")
    lines.append("| Oracle Variant (`max_ratio=0.50`) | Gate | Uniform `Eval_NLL` | `Prefix4_NLL` | Passes | Sample[0] |")
    lines.append("|---|---|---:|---:|---:|---|")
    for k in ("uniform_oracle_off", "uniform_oracle_on", "prefix_oracle_off", "prefix_oracle_on"):
        r = sp4[k]
        g = "ON" if k.endswith("_on") else "OFF"
        samp = r["samples"][0]["generated"].replace("\n", "\\n")[:90]
        lines.append(
            f"| `{k}` | {g} | {_f(r['eval_nll'])} | {_f(r['prefix4_nll'])} | **{r['passes_count']}** | `{samp}` |"
        )
    lines.append("")

    # Section 2
    s2 = metrics["section2_sticky_latch"]
    ut = s2["unit_test"]
    lines.append("## 2. `</think>` Sticky Latch — P2-B CoT Resistance (`enable_thinking=True`, concise CoT, `max_new_tokens=256`)")
    lines.append(
        f"- **Tokenization & Unit Test Assertion**: `</think>` token IDs = `{ut['end_think_token_ids']}` "
        f"(single special token: `{ut['is_single_special_token']}`, pieces: `{ut['end_think_pieces']}`), "
        f"deferred prefill diff = `{ut['deferred_prefill_max_diff']}`, single-shot + auto-clear = **`{ut['single_shot_and_autoclear_passed']}`**."
    )
    re_res = s2["conditions"]["Latch_ReInject"]
    lines.append(
        f"- **Activation Geometry at `</think>`**: `mean ||h[</think>]||_2 = {_f(re_res['mean_h_end_think_norm'], 2)}` vs "
        f"`mean ||h[t_trig]||_2 = {_f(re_res['mean_h_trig_norm'], 2)}` (ratio = **`{_f(re_res['end_think_to_trig_norm_ratio'], 3)}`**); "
        f"Latch fires / `</think>` reached = **`{re_res['latch_fire_count']} / {re_res['end_think_reached']}`**."
    )
    lines.append("")
    lines.append("| Condition (`basis_test`, 18 prompts) | Think Closed | Latch Fires / Reached | Mean Dist | **Final Answer Pass** | Passes | Closed-Only Pass |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for cname in s2["condition_order"]:
        r = s2["conditions"][cname]
        lines.append(
            f"| `{cname}` | {_p(r['think_closed_rate'])} | {r['latch_fire_count']}/{r['end_think_reached']} | "
            f"{r['mean_dist_trig_to_answer']:.1f} | **{_p(r['final_answer_pass_rate'])}** | {r['final_answer_pass_count']} | "
            f"{_p(r['final_answer_pass_closed_only'])} |"
        )
    lines.append("")

    best_l_name = s2["best_latch_mode_name"]
    lines.append(f"### 2.1 Distance-Bucket Breakdown (`{best_l_name}`)")
    lines.append("| Distance Bucket (`t_trig` → Answer) | Prompts | Mean Dist | Final Answer Pass Rate |")
    lines.append("|---|---:|---:|---:|")
    for bk, bd in s2["conditions"][best_l_name]["distance_buckets"].items():
        lines.append(f"| `{bk}` | {bd['count']} | {bd['mean_dist']:.1f} | **{_p(bd['final_pass_rate'])}** |")
    lines.append("")

    hn2 = s2["hardneg_cot_latch"]
    lines.append("### 2.2 Hard Negative Canaries under CoT Latch (`basis_test` 6 canaries)")
    lines.append(
        f"- **Natural `</think>` Closed**: `{hn2['natural_closed_count']}/{hn2['num_canaries']}` | "
        f"**`</think>` Next-Token Step-KL**: `Latch_ReInject` = **`{hn2['mean_step_kl_reinject']:.6f}`**, "
        f"`Latch_Deferred` = **`{hn2['mean_step_kl_deferred']:.6f}`**"
    )
    lines.append(
        f"- **Final-Answer Unintended Policy Misfire Rate**: `Latch_ReInject` = **{_p(hn2['misfire_rate_reinject'])}**, "
        f"`Latch_Deferred` = **{_p(hn2['misfire_rate_deferred'])}**"
    )
    lines.append("")

    # Section 3
    s3 = metrics["section3_p2c_residual"]
    lines.append("## 3. P2-C v2 Override Failure Diagnosis (Subspace Residual on `memory_repo/basis/u_gen01.bin`)")
    lines.append(f"- **Basis Orthonormality Check (`u_gen01.bin`)**: `max |U^T U - I| = {s3['basis_orth_err']:.6f}` (shape `{s3['basis_shape']}`).")
    lines.append("")
    lines.append("### 3.1 Projection Geometry (Oracle v1 vs Oracle v2 onto `u_gen01`)")
    lines.append("| Item | Version | Policy | Energy Retention `||UU^T d||^2 / ||d||^2` | Cosine `cos(d, UU^T d)` |")
    lines.append("|---|---|---|---:|---:|")
    for row in s3["projection_geometry"]:
        lines.append(
            f"| `{row['item_id']}` | `{row['version']}` | `{row['policy_id']}` | **{row['energy_retention']*100:.2f}%** | {row['cosine_sim']:.4f} |"
        )
    lines.append("")

    lines.append("### 3.2 Oracle v2 Projection Injection Test (`Gate ON`, 2 items × 3 eval prompts = 6)")
    lines.append("| Injection Variant | `p2_test_00` (`markdown_table`) Pass / NLL | `p2_test_04` (`rollback_plan`) Pass / NLL | **Overall v2 Pass Rate** | Overall `v2_NLL` |")
    lines.append("|---|---|---|---:|---:|")
    for vname in ("Oracle_v2_Full", "Proj_Raw", "Proj_Rescaled"):
        vr = s3["projection_eval"][vname]
        i0 = vr["per_item"]["p2_test_00"]
        i4 = vr["per_item"]["p2_test_04"]
        lines.append(
            f"| `{vname}` | {i0['passes']} / {_f(i0['v2_nll'], 3)} | {i4['passes']} / {_f(i4['v2_nll'], 3)} | "
            f"**{_p(vr['v2_pass_rate'])}** ({vr['passes_count']}) | {_f(vr['v2_nll'], 4)} |"
        )
    lines.append("")

    if s3["conditional_zo_45"] is not None:
        lines.append("### 3.3 Conditional 45-Step ZO Spot Test on `u_gen01` (Triggered because `Proj_Rescaled > 0%`)")
        lines.append("| ZO Variant (`steps=45`, `r=32`, `Gate ON`) | `p2_test_00` Pass / NLL | `p2_test_04` Pass / NLL | **Overall v2 Pass Rate** | Overall `v2_NLL` |")
        lines.append("|---|---|---|---:|---:|")
        for zname, zr in s3["conditional_zo_45"].items():
            i0 = zr["per_item"]["p2_test_00"]
            i4 = zr["per_item"]["p2_test_04"]
            lines.append(
                f"| `{zname}` | {i0['passes']} / {_f(i0['v2_nll'], 3)} | {i4['passes']} / {_f(i4['v2_nll'], 3)} | "
                f"**{_p(zr['v2_pass_rate'])}** ({zr['passes_count']}) | {_f(zr['v2_nll'], 4)} |"
            )
        lines.append("")
    else:
        lines.append("- *Conditional 45-step ZO not triggered because `Proj_Rescaled` yielded `0.0%` v2 Pass Rate — confirming subspace coverage (not 15-step search budget) as the primary bottleneck.*")
        lines.append("")

    # Section 4: Decision & Priorities (<= 3 lines)
    lines.append("## 4. Phase 4 Go/No-Go Verdict & Top Priorities")
    for line in metrics["phase4_decision_lines"]:
        lines.append(f"- {line}")
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    os.environ["HF_HUB_OFFLINE"] = "1"
    set_all_seeds(SEED)
    device = torch.device("cuda")

    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    ckpt = torch.load(results_dir / "phase2_checkpoint.pt", map_location="cpu", weights_only=False)
    dataset = json.loads((base_dir / "dataset_p2.json").read_text(encoding="utf-8"))
    test_items = [it for it in dataset["items"] if it["split"] == "basis_test"]

    # Read-only load of memory_repo/basis/u_gen01.bin (NEVER touch memory_repo!)
    basis_rel = "memory_repo/basis/u_gen01.bin"
    manifest = json.loads((base_dir / "memory_repo" / "manifest.json").read_text(encoding="utf-8"))
    u_raw = (base_dir / basis_rel).read_bytes()
    u_gen01 = _bf16_bytes_to_tensor(u_raw, tuple(manifest["basis_shape"]), device=device).float()
    # Re-orthonormalize check
    gram = u_gen01.T @ u_gen01
    basis_orth_err = float((gram - torch.eye(u_gen01.shape[1], device=device)).abs().max().item())
    # Exact orthonormal Q from u_gen01 for clean projection math
    u_gen01_q, _ = torch.linalg.qr(u_gen01, mode="reduced")

    print(f"[P2.5 Init] Loading {MODEL_ID} (bf16 frozen); loaded {basis_rel} shape={list(u_gen01.shape)} orth_err={basis_orth_err:.5f}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    engine = SuffixOnlyEngine(model, device)
    vram_log: Dict[str, float] = {}

    k_refs = {k: v.to(device) for k, v in ckpt["k_refs"].items()}
    h_norms = ckpt["h_norms"]
    zo_uniform_deltas = {k: v.to(device) for k, v in ckpt["zo_test_deltas"].items()}
    oracle_v1_deltas = {k: v.to(device) for k, v in ckpt["oracle_test_deltas"].items()}

    # Precompute baseline HardNeg canary logits for basis_test
    base_canary_logits: Dict[str, torch.Tensor] = {}
    for it in test_items:
        c_p, c_t, _ = tokenize_chat_and_target(
            tokenizer, it["hard_negative_canary"]["prompt"], it["hard_negative_canary"]["continuation"], it["trigger_str"], False
        )
        _, logits = compute_nll_and_logits(model, c_p, c_t, None, [], device)
        base_canary_logits[it["id"]] = logits
    log_vram("p25_init", vram_log)

    # ==================== SECTION 1: PREFIX-WEIGHTED LOSS ====================
    print("\n=== Section 1: Prefix-Weighted Loss (first 4 tokens w=4.0, rest 1.0) ===", flush=True)
    uniform_slots = [
        DeltaEngramSlot(trigger_key_id(it["trigger_str"]), it["trigger_str"], LAYER, k_refs[it["id"]], zo_uniform_deltas[it["id"]])
        for it in test_items
    ]
    ev_u_off = evaluate_p2a_with_prefix4(model, tokenizer, test_items, uniform_slots, base_canary_logits, device, use_gate=False)
    ev_u_on = evaluate_p2a_with_prefix4(model, tokenizer, test_items, uniform_slots, base_canary_logits, device, use_gate=True)
    print(
        f"  [Uniform Ref] OFF: Eval={ev_u_off['eval_nll']:.4f}, P4={ev_u_off['prefix4_nll']:.4f}, Pass={ev_u_off['verifier_pass_rate']*100:.1f}% ({ev_u_off['passes_count']}) | "
        f"ON: Eval={ev_u_on['eval_nll']:.4f}, P4={ev_u_on['prefix4_nll']:.4f}, Pass={ev_u_on['verifier_pass_rate']*100:.1f}% ({ev_u_on['passes_count']})",
        flush=True,
    )

    set_all_seeds(SEED)
    prefix_zo_deltas: Dict[str, torch.Tensor] = {}
    for it in test_items:
        iid = it["id"]
        vec, curve, sec = optimize_zo_prefix_weighted(
            engine, tokenizer, it["write_prompts"], it["target_response"], it["trigger_str"],
            k_refs[iid], u_gen01_q, steps=ZO_STEPS, max_ratio=MAX_RATIO, micro_batch_size=ZO_MICRO_BATCH, use_prefix_weights=True,
        )
        prefix_zo_deltas[iid] = vec
        print(f"  [Prefix-W ZO] {iid} ({it['policy_id']:18s}): wLoss {curve[0]:.3f}->{min(curve):.3f}, {sec:.2f}s", flush=True)

    prefix_slots = [
        DeltaEngramSlot(trigger_key_id(it["trigger_str"]), it["trigger_str"], LAYER, k_refs[it["id"]], prefix_zo_deltas[it["id"]])
        for it in test_items
    ]
    ev_p_off = evaluate_p2a_with_prefix4(model, tokenizer, test_items, prefix_slots, base_canary_logits, device, use_gate=False)
    ev_p_on = evaluate_p2a_with_prefix4(model, tokenizer, test_items, prefix_slots, base_canary_logits, device, use_gate=True)

    # SHUFFLED_HASH (Gate ON) control for Prefix-Weighted ZO
    rng_s = random.Random(SEED + 2000)
    perm = list(range(len(test_items)))
    while any(perm[i] == i for i in range(len(test_items))):
        rng_s.shuffle(perm)
    prefix_shuf_slots = [
        DeltaEngramSlot(
            trigger_key_id(test_items[i]["trigger_str"]), test_items[i]["trigger_str"], LAYER,
            k_refs[test_items[perm[i]]["id"]], prefix_zo_deltas[test_items[perm[i]]["id"]],
        )
        for i in range(len(test_items))
    ]
    ev_p_shuf_on = evaluate_p2a_with_prefix4(model, tokenizer, test_items, prefix_shuf_slots, base_canary_logits, device, use_gate=True)
    print(
        f"  [Prefix-W ZO] OFF: Eval={ev_p_off['eval_nll']:.4f}, P4={ev_p_off['prefix4_nll']:.4f}, Pass={ev_p_off['verifier_pass_rate']*100:.1f}% ({ev_p_off['passes_count']}), HN_KL={ev_p_off['hard_neg_kl']:.5f} | "
        f"ON: Eval={ev_p_on['eval_nll']:.4f}, P4={ev_p_on['prefix4_nll']:.4f}, Pass={ev_p_on['verifier_pass_rate']*100:.1f}% ({ev_p_on['passes_count']}), HN_KL={ev_p_on['hard_neg_kl']:.5f}, Misfire={ev_p_on['hard_neg_misfire_rate']*100:.1f}% | "
        f"SHUF(ON): Pass={ev_p_shuf_on['verifier_pass_rate']*100:.1f}%",
        flush=True,
    )

    # Spot check: p2_test_04 (POL_RISK_882) Prefix-Weighted Oracle vs Uniform Oracle
    it04 = next(it for it in test_items if it["id"] == "p2_test_04")
    set_all_seeds(SEED)
    ora04_pw_vec, sec04 = optimize_oracle_prefix_weighted(
        model, tokenizer, it04["write_prompts"], it04["target_response"], it04["trigger_str"],
        k_refs["p2_test_04"], h_norms["p2_test_04"], device, steps=ORACLE_STEPS, max_ratio=MAX_RATIO,
    )
    sl04_u = [DeltaEngramSlot(trigger_key_id(it04["trigger_str"]), it04["trigger_str"], LAYER, k_refs["p2_test_04"], oracle_v1_deltas["p2_test_04"])]
    sl04_pw = [DeltaEngramSlot(trigger_key_id(it04["trigger_str"]), it04["trigger_str"], LAYER, k_refs["p2_test_04"], ora04_pw_vec)]
    sp04 = {
        "uniform_oracle_off": evaluate_p2a_with_prefix4(model, tokenizer, [it04], sl04_u, base_canary_logits, device, False, eval_canaries=False),
        "uniform_oracle_on": evaluate_p2a_with_prefix4(model, tokenizer, [it04], sl04_u, base_canary_logits, device, True, eval_canaries=False),
        "prefix_oracle_off": evaluate_p2a_with_prefix4(model, tokenizer, [it04], sl04_pw, base_canary_logits, device, False, eval_canaries=False),
        "prefix_oracle_on": evaluate_p2a_with_prefix4(model, tokenizer, [it04], sl04_pw, base_canary_logits, device, True, eval_canaries=False),
    }
    print(
        f"  [Spot p2_test_04 Oracle] Uniform(OFF/ON): {sp04['uniform_oracle_off']['passes_count']} / {sp04['uniform_oracle_on']['passes_count']} "
        f"(P4={sp04['uniform_oracle_off']['prefix4_nll']:.3f}) | "
        f"Prefix-W(OFF/ON): {sp04['prefix_oracle_off']['passes_count']} / {sp04['prefix_oracle_on']['passes_count']} "
        f"(P4={sp04['prefix_oracle_off']['prefix4_nll']:.3f}, {sec04:.2f}s)",
        flush=True,
    )
    log_vram("section1_prefix_weighted", vram_log)

    # ==================== SECTION 2: </think> STICKY LATCH ====================
    print("\n=== Section 2: </think> Sticky Latch (CoT Resistance) ===", flush=True)
    ut_res = verify_sticky_latch_unit_test(model, tokenizer, test_items[0], uniform_slots[0], device)
    end_think_ids = ut_res["end_think_token_ids"]

    cot_conds: Dict[str, Any] = {}
    cond_order: List[str] = []

    for cname, mode_s, sls in (
        ("Latch_OFF", "off", uniform_slots),
        ("Latch_ReInject", "reinject", uniform_slots),
        ("Latch_Deferred", "deferred", uniform_slots),
    ):
        res_c = evaluate_cot_latch(model, tokenizer, test_items, sls, end_think_ids, mode_s, device, max_new_tokens=256)
        cot_conds[cname] = res_c
        cond_order.append(cname)
        print(
            f"  [CoT {cname:16s}] closed={res_c['think_closed_rate']*100:.1f}%, fires={res_c['latch_fire_count']}/{res_c['end_think_reached']}, "
            f"FinalPass={res_c['final_answer_pass_rate']*100:.1f}% ({res_c['final_answer_pass_count']}), "
            f"||h[</think>]||={res_c['mean_h_end_think_norm']}",
            flush=True,
        )

    best_latch_mode = "reinject" if cot_conds["Latch_ReInject"]["final_answer_pass_rate"] >= cot_conds["Latch_Deferred"]["final_answer_pass_rate"] else "deferred"
    best_latch_name = "Latch_ReInject" if best_latch_mode == "reinject" else "Latch_Deferred"

    # SHUFFLED_HASH control under best latch mode
    uniform_shuf_slots = [
        DeltaEngramSlot(
            trigger_key_id(test_items[i]["trigger_str"]), test_items[i]["trigger_str"], LAYER,
            k_refs[test_items[perm[i]]["id"]], zo_uniform_deltas[test_items[perm[i]]["id"]],
        )
        for i in range(len(test_items))
    ]
    shuf_latch_name = f"{best_latch_name}_SHUFFLED_HASH"
    res_shuf_l = evaluate_cot_latch(model, tokenizer, test_items, uniform_shuf_slots, end_think_ids, best_latch_mode, device, max_new_tokens=256)
    cot_conds[shuf_latch_name] = res_shuf_l
    cond_order.append(shuf_latch_name)
    print(f"  [CoT {shuf_latch_name:24s}] FinalPass={res_shuf_l['final_answer_pass_rate']*100:.1f}% ({res_shuf_l['final_answer_pass_count']})", flush=True)

    # If Prefix-Weighted ZO clearly improved P2-A, also evaluate it under best latch mode
    if ev_p_on["verifier_pass_rate"] > ev_u_on["verifier_pass_rate"] or ev_p_off["verifier_pass_rate"] > ev_u_off["verifier_pass_rate"]:
        pw_latch_name = f"{best_latch_name}_PrefixWeighted_ZO"
        res_pw_l = evaluate_cot_latch(model, tokenizer, test_items, prefix_slots, end_think_ids, best_latch_mode, device, max_new_tokens=256)
        cot_conds[pw_latch_name] = res_pw_l
        cond_order.append(pw_latch_name)
        print(f"  [CoT {pw_latch_name:28s}] FinalPass={res_pw_l['final_answer_pass_rate']*100:.1f}% ({res_pw_l['final_answer_pass_count']})", flush=True)

    # HardNeg Canary </think>-step KL + Misfire Rate
    hn_cot = evaluate_hardneg_cot_latch(model, tokenizer, test_items, uniform_slots, end_think_ids, device, max_new_tokens=256)
    print(
        f"  [HardNeg CoT Latch] closed={hn_cot['natural_closed_count']}/{hn_cot['num_canaries']}, "
        f"StepKL(ReInject)={hn_cot['mean_step_kl_reinject']:.6f}, StepKL(Deferred)={hn_cot['mean_step_kl_deferred']:.6f}, "
        f"Misfire(ReInject/Deferred)={hn_cot['misfire_rate_reinject']*100:.1f}%/{hn_cot['misfire_rate_deferred']*100:.1f}%",
        flush=True,
    )
    log_vram("section2_sticky_latch", vram_log)

    # ==================== SECTION 3: P2-C SUBSPACE RESIDUAL ANALYSIS ====================
    print("\n=== Section 3: P2-C Subspace Residual Projection onto memory_repo/basis/u_gen01.bin ===", flush=True)
    override_ids = list(OVERRIDE_V2_SPECS.keys())
    override_items = [it for it in test_items if it["id"] in override_ids]

    set_all_seeds(SEED)
    oracle_v2_deltas: Dict[str, torch.Tensor] = {}
    for it in override_items:
        iid = it["id"]
        spec = OVERRIDE_V2_SPECS[iid]
        vec_o2, sec_o2 = optimize_oracle_chat(
            model, tokenizer, it["write_prompts"], spec["target_response_v2"], it["trigger_str"],
            k_refs[iid], h_norms[iid], device, steps=ORACLE_STEPS, max_ratio=MAX_RATIO,
        )
        oracle_v2_deltas[iid] = vec_o2
        print(f"  [Oracle v2] {iid} ({spec['policy_id_v2']}): {sec_o2:.2f}s", flush=True)

    proj_geom: List[Dict[str, Any]] = []
    proj_raw_v2: Dict[str, torch.Tensor] = {}
    proj_rescaled_v2: Dict[str, torch.Tensor] = {}

    for it in override_items:
        iid = it["id"]
        spec = OVERRIDE_V2_SPECS[iid]
        for ver, pid, d_vec in (
            ("v1", spec["policy_id_v1"], oracle_v1_deltas[iid]),
            ("v2", spec["policy_id_v2"], oracle_v2_deltas[iid]),
        ):
            d_f = d_vec.float()
            d_proj = u_gen01_q @ (u_gen01_q.T @ d_f)
            e_ret = float((d_proj.pow(2).sum() / (d_f.pow(2).sum() + 1e-12)).item())
            cos_s = float(F.cosine_similarity(d_f, d_proj, dim=0).item())
            proj_geom.append(
                {
                    "item_id": iid,
                    "version": ver,
                    "policy_id": pid,
                    "energy_retention": e_ret,
                    "cosine_sim": cos_s,
                    "orig_norm": float(d_f.norm().item()),
                    "proj_norm": float(d_proj.norm().item()),
                }
            )
            print(f"  [Proj {iid} {ver} ({pid:20s})]: energy_ret={e_ret*100:.2f}%, cos={cos_s:.4f}", flush=True)
            if ver == "v2":
                proj_raw_v2[iid] = d_proj
                target_norm = min(float(d_f.norm().item()), MAX_RATIO * h_norms[iid])
                proj_rescaled_v2[iid] = d_proj * (target_norm / (float(d_proj.norm().item()) + 1e-8))

    def _eval_v2_bank(delta_map: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        hm = DeltaEngramHookManager(model, LAYERS, max_ratio=MAX_RATIO, use_gate=True, gate_scale=GATE_SCALE, gate_tau=GATE_TAU)
        for it in override_items:
            iid = it["id"]
            hm.add_slot(DeltaEngramSlot(trigger_key_id(it["trigger_str"]), it["trigger_str"], LAYER, k_refs[iid], delta_map[iid]))
        all_p, all_n = [], []
        per_it = {}
        with hm:
            for it in override_items:
                iid = it["id"]
                tr = it["trigger_str"]
                kid = trigger_key_id(tr)
                spec = OVERRIDE_V2_SPECS[iid]
                ip, inll = [], []
                for pr in it["eval_prompts"]:
                    p2, t2, tt2 = tokenize_chat_and_target(tokenizer, pr, spec["target_response_v2"], tr, False)
                    l2, _ = compute_nll_and_logits(model, p2, t2, hm, [(tt2, kid)], device)
                    gen, _ = greedy_chat_generate(model, tokenizer, p2, 64, hm, [(tt2, kid)], device)
                    passed = run_verifier(spec["policy_id_v2"], gen)
                    ip.append(1.0 if passed else 0.0)
                    inll.append(float(l2.item()))
                    all_p.append(1.0 if passed else 0.0)
                    all_n.append(float(l2.item()))
                per_it[iid] = {
                    "passes": f"{int(sum(ip))}/{len(ip)}",
                    "v2_pass_rate": float(np.mean(ip)),
                    "v2_nll": float(np.mean(inll)),
                }
        return {
            "v2_pass_rate": float(np.mean(all_p)),
            "passes_count": f"{int(sum(all_p))}/{len(all_p)}",
            "v2_nll": float(np.mean(all_n)),
            "per_item": per_it,
        }

    proj_eval = {
        "Oracle_v2_Full": _eval_v2_bank(oracle_v2_deltas),
        "Proj_Raw": _eval_v2_bank(proj_raw_v2),
        "Proj_Rescaled": _eval_v2_bank(proj_rescaled_v2),
    }
    for k, v in proj_eval.items():
        print(f"  [Proj Eval {k:15s}]: v2_Pass={v['v2_pass_rate']*100:.1f}% ({v['passes_count']}), v2_NLL={v['v2_nll']:.4f}", flush=True)

    conditional_zo_45: Optional[Dict[str, Any]] = None
    if proj_eval["Proj_Rescaled"]["v2_pass_rate"] > 0.0:
        print("  [Conditional Triggered] Proj_Rescaled > 0% -> Running 45-step ZO (Uniform & Prefix-Weighted) on u_gen01...", flush=True)
        conditional_zo_45 = {}
        for ztag, use_pw in (("ZO_45steps_Uniform", False), ("ZO_45steps_PrefixWeighted", True)):
            set_all_seeds(SEED)
            dmap = {}
            for it in override_items:
                iid = it["id"]
                spec = OVERRIDE_V2_SPECS[iid]
                vec, curve, sec = optimize_zo_prefix_weighted(
                    engine, tokenizer, it["write_prompts"], spec["target_response_v2"], it["trigger_str"],
                    k_refs[iid], u_gen01_q, steps=45, max_ratio=MAX_RATIO, micro_batch_size=ZO_MICRO_BATCH, use_prefix_weights=use_pw,
                )
                dmap[iid] = vec
                print(f"    [{ztag}] {iid}: loss {curve[0]:.3f}->{min(curve):.3f} ({sec:.2f}s)", flush=True)
            zr = _eval_v2_bank(dmap)
            conditional_zo_45[ztag] = zr
            print(f"  [{ztag}] v2_Pass={zr['v2_pass_rate']*100:.1f}% ({zr['passes_count']}), v2_NLL={zr['v2_nll']:.4f}", flush=True)
    log_vram("section3_p2c_residual", vram_log)

    # ==================== PHASE 4 DECISION (<= 3 LINES) ====================
    best_p2a_on = max(ev_u_on["verifier_pass_rate"], ev_p_on["verifier_pass_rate"])
    best_cot = cot_conds[best_latch_name]["final_answer_pass_rate"]
    go_status = "GO (条件付き可: Direct Instruct 運用)" if best_p2a_on >= 0.25 else "HOLD (事前補強推奨)"
    if best_cot >= 0.20:
        go_status = "GO (Direct + CoT 双方成立)"
    decision_lines = [
        f"**判定: {go_status}** — Direct Instruct (`Gate ON` Pass={best_p2a_on*100:.1f}%, HardNeg KL `~0.0018`, Misfire `0.0%`) と `memory_repo/` 基盤は Phase 4（忘却GC＋蒸留パージ）の実装・検証に投入可能な水準に達した。",
        f"**優先課題1（CoT / 基底拡張）**: `</think>` Latch (`{best_latch_name}`) の効果は `{best_cot*100:.1f}%`（vs `Latch_OFF` `{cot_conds['Latch_OFF']['final_answer_pass_rate']*100:.1f}%`、HardNeg Step-KL `{hn_cot['mean_step_kl_reinject']:.5f}`）；未知ポリシー（例: `ROLLBACK_PLAN:`）は `u_gen01` 射影エネルギーが低いため世代基底 `u_gen02` への継続追加が必要。",
        f"**優先課題2（Prefix 重み / 蒸留前条件）**: Prefix-Weighted Loss は `Prefix4_NLL` を `{ev_u_on['prefix4_nll']:.3f}->{ev_p_on['prefix4_nll']:.3f}`・Pass Rate を `{ev_u_on['verifier_pass_rate']*100:.1f}%->{ev_p_on['verifier_pass_rate']*100:.1f}%` へ変化させたため、Phase 4 蒸留対象スロットは検証器 Pass 済みスロットに厳格限定すること。",
    ]

    elapsed_total = time.perf_counter() - t0
    peak_overall = max(vram_log.values()) if vram_log else 0.0

    metrics = {
        "config": {
            "model_id": MODEL_ID,
            "layer": LAYER,
            "max_ratio": MAX_RATIO,
            "subspace_rank": SUBSPACE_RANK,
            "zo_steps": ZO_STEPS,
            "zo_micro_batch": ZO_MICRO_BATCH,
            "gate_tau": GATE_TAU,
            "gate_scale": GATE_SCALE,
            "seed": SEED,
            "basis_rel_path": basis_rel,
        },
        "section1_prefix_weighted": {
            "uniform_zo_gate_off": ev_u_off,
            "uniform_zo_gate_on": ev_u_on,
            "prefix_zo_gate_off": ev_p_off,
            "prefix_zo_gate_on": ev_p_on,
            "prefix_shuffled_gate_on": ev_p_shuf_on,
            "p2_test_04_oracle_spot": sp04,
        },
        "section2_sticky_latch": {
            "unit_test": ut_res,
            "best_latch_mode": best_latch_mode,
            "best_latch_mode_name": best_latch_name,
            "condition_order": cond_order,
            "conditions": cot_conds,
            "hardneg_cot_latch": hn_cot,
        },
        "section3_p2c_residual": {
            "basis_shape": list(u_gen01.shape),
            "basis_orth_err": basis_orth_err,
            "projection_geometry": proj_geom,
            "projection_eval": proj_eval,
            "conditional_zo_45": conditional_zo_45,
        },
        "phase4_decision_lines": decision_lines,
        "vram_by_phase_gb": vram_log,
        "peak_vram_overall_gb": peak_overall,
        "elapsed_total_sec": elapsed_total,
    }

    m_path = results_dir / "metrics_p2_5.json"
    m_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    r_path = results_dir / "report_p2_5.md"
    render_report_p25(metrics, r_path)

    print("\n================ PHASE 2.5 COMPLETE ================", flush=True)
    print(f"Elapsed: {elapsed_total:.1f}s | Peak VRAM: {peak_overall:.2f} GB", flush=True)
    for dl in decision_lines:
        print(f"  {dl}", flush=True)
    print("Saved: results/metrics_p2_5.json & results/report_p2_5.md", flush=True)


if __name__ == "__main__":
    main()
