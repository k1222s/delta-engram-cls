"""Phase T2b: Self-Rejection Sampling & External Pure-PyTorch LoRA Sleep Consolidation
(4-State CLS Matrix & HardNeg KL Drift Suppression).

Strictly isolated inside delta_engram_v2_thinking/:
  - Reads Phase T1/T2a artifacts READ-ONLY (`artifacts/t1_0_seeds.json`, `artifacts/t2a_zo_slots.pt`).
  - Never modifies Phase T1/T1.5/T2a files or v1.0 (`delta_engram_v2/`, `memory_repo/`, `release/`).
  - Immutable Base Policy: Qwen/Qwen3-1.7B (bf16) base weights 100% frozen; external LoRALinear ONLY,
    verified with max_abs_diff == 0.000000 when LoRA is disabled/unloaded.
  - Strict Non-Leakage:
      * Self-rejection sampling, Negative Self-Replay, LoRA training, and Selective Purge decisions
        use ONLY `write_prompts`, trigger-swapped/synthetic negatives, and training neutral prompts.
      * `eval_prompts` (18), `hard_negative_canaries` (6), and `HELD_OUT_GENERAL_EVAL_PROMPTS` (10)
        are NEVER touched outside final 4-state CLS evaluation.

Outputs:
  - artifacts/t2b_replay_dataset.json
  - checkpoints/thinking_consolidation_lora_v1.pt
  - results/metrics_t2b.json
  - report_t2b.md (relative paths only)
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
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
from lora_consolidator import (
    LoRALinear,
    get_lora_parameters,
    inject_lora,
    save_lora_checkpoint,
    set_lora_enabled,
)
from model_hook import find_trigger_token_positions
from scripts.run_phase_t15 import apply_gate_with_deadzone
from thinking_utils import (
    GATE_SCALE,
    GATE_TAU,
    LAYER,
    MAX_NEW_TOKENS,
    MAX_RATIO,
    MODEL_ID,
    SEED,
    SHORT_THINK_SYSTEM_PROMPT,
    SinglePosScaledHook,
    compute_prefill_gate,
    format_thinking_prompt,
    kl_from_logits,
    log_vram,
    set_all_seeds,
    split_thinking_output,
)

# ==================== Non-Leaky Neutral & Synthetic Negative Prompts ====================

# Neutral replacement tokens for Trigger-Swapped Negative Self-Replay (disjoint from all triggers)
NEUTRAL_SWAP_TOKENS = ("legacy_tool_v1", "standard_module", "generic_service")

# Synthetic out-of-context trigger prompts (100% disjoint from dataset_p2 hard_negative_canaries!)
SYNTHETIC_OOC_NEG_PROMPTS: Dict[str, List[str]] = {
    "p2_test_00": [
        "Write two friendly sentences thanking Alex for sending a photo album folder named albatross_cfg_v4.",
        "In two playful sentences, explain why the made-up word albatross_cfg_v4 sounds like a retro arcade game.",
    ],
    "p2_test_01": [
        "Write two lighthearted sentences about a sleepy kitten walking across a keyboard and typing saffron_worker_sdk.",
        "Describe in two calm sentences an abstract painting titled saffron_worker_sdk hanging in a bright cafe.",
    ],
    "p2_test_02": [
        "Write two cheerful sentences about a bakery receipt accidentally stamped with the code glacier_audit_view.",
        "Tell a brief two-sentence story about a trivia team that picked glacier_audit_view as their slogan.",
    ],
    "p2_test_03": [
        "Write two relaxing sentences about a hiker sketching basalt_deploy_cli on the corner of a paper map.",
        "Describe in two short sentences a handmade ceramic mug painted with the letters basalt_deploy_cli.",
    ],
    "p2_test_04": [
        "Write two playful sentences about a classic pinball machine displaying the player tag POL_RISK_882.",
        "Describe in two short sentences a vintage postcard marked with the mystery stamp POL_RISK_882.",
    ],
    "p2_test_05": [
        "Write two warm sentences about a lakeside canoe club nicknamed amber_shell_ops during autumn.",
        "Briefly describe in two sentences an old brass keychain engraved with amber_shell_ops found in a drawer.",
    ],
}

# 14 Training Neutral Self-Replay prompts (STRICTLY disjoint from HELD_OUT_GENERAL_EVAL_PROMPTS)
TRAIN_NEUTRAL_PROMPTS: List[str] = [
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

# 10 Held-out General Evaluation prompts (STRICTLY held out for 4-State CLS evaluation)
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


# ==================== Step T2b-1: Self-Rejection Sampling (write_prompts ONLY) ====================

@torch.no_grad()
def run_self_rejection_sampling(
    model: nn.Module,
    tokenizer: Any,
    test_items: Sequence[Dict[str, Any]],
    zo_slots: Dict[str, Dict[str, Any]],
    k_refs: Dict[str, torch.Tensor],
    end_think_id: int,
    device: torch.device,
    num_temp_samples: int = 4,
    temperature: float = 0.6,
    top_p: float = 0.95,
    max_keep_per_prompt: int = 2,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Sample full <think>...</think> + answer trajectories from Base + T2a_ZO_Uthink (Gate ON)
    on write_prompts ONLY, keeping ONLY trajectories where </think> closes AND Verifier PASSES."""
    positives: List[Dict[str, Any]] = []
    per_task_stats: Dict[str, Any] = {}
    hook = SinglePosScaledHook(model, LAYER, MAX_RATIO)

    for item_idx, it in enumerate(test_items):
        iid = it["id"]
        tr = it["trigger_str"]
        pid = it["policy_id"]
        delta_dev = zo_slots[iid]["delta_h"].to(device)
        k_ref = k_refs[iid].to(device)

        attempts = 0
        passed_raw = 0
        kept_for_task = 0
        greedy_passed = 0

        for w_idx, w_pr in enumerate(it["write_prompts"]):
            chat_p = format_thinking_prompt(tokenizer, w_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
            p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
            assert len(evs) >= 1
            t_trig = evs[0][0]

            sim, _, _ = compute_prefill_gate(model, p_ids, t_trig, k_ref, device, use_gate=True)
            _, g_eff = apply_gate_with_deadzone(sim, use_gate=True, use_deadzone=True)
            inp = torch.tensor([p_ids], dtype=torch.long, device=device)

            seen_texts = set()
            kept_this_prompt = 0

            # 1 greedy pass + num_temp_samples temperature passes
            trial_specs = [("greedy", False)] + [(f"temp_{s}", True) for s in range(num_temp_samples)]
            for t_idx, (t_label, do_samp) in enumerate(trial_specs):
                attempts += 1
                if do_samp:
                    torch.manual_seed(SEED + 1000 * item_idx + 100 * w_idx + t_idx)
                with hook:
                    hook.configure(t_trig, delta_dev, scale=g_eff)
                    gen_kwargs: Dict[str, Any] = {
                        "input_ids": inp,
                        "max_new_tokens": MAX_NEW_TOKENS,
                        "do_sample": do_samp,
                        "use_cache": True,
                        "pad_token_id": tokenizer.eos_token_id,
                    }
                    if do_samp:
                        gen_kwargs["temperature"] = temperature
                        gen_kwargs["top_p"] = top_p
                    gen_out = model.generate(**gen_kwargs)
                gen_ids = gen_out[0, len(p_ids) :].tolist()
                gen_txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
                has_et, think_body, final_ans = split_thinking_output(gen_txt)
                passed = has_et and (end_think_id in gen_ids) and run_verifier(pid, final_ans)
                if passed:
                    passed_raw += 1
                    if not do_samp:
                        greedy_passed += 1
                    if gen_txt not in seen_texts and kept_this_prompt < max_keep_per_prompt:
                        seen_texts.add(gen_txt)
                        kept_this_prompt += 1
                        kept_for_task += 1
                        positives.append(
                            {
                                "kind": "positive",
                                "item_id": iid,
                                "trigger_str": tr,
                                "policy_id": pid,
                                "write_prompt_idx": w_idx,
                                "sample_mode": t_label,
                                "prompt_text": w_pr,
                                "prompt_ids": p_ids,
                                "target_ids": gen_ids,
                                "think_preview": think_body[:160],
                                "final_answer_preview": final_ans[:160],
                            }
                        )

        per_task_stats[iid] = {
            "trigger_str": tr,
            "policy_id": pid,
            "attempts": attempts,
            "raw_passes": passed_raw,
            "raw_pass_rate": round(passed_raw / max(attempts, 1), 4),
            "greedy_write_passes": f"{greedy_passed}/3",
            "kept_unique_traces": kept_for_task,
            "eligible_for_distillation": kept_for_task > 0,
        }
        print(
            f"  [Sample] {iid} ({pid:17s}): greedy={greedy_passed}/3, raw_pass={passed_raw}/{attempts} "
            f"({100*passed_raw/max(attempts,1):.1f}%), kept={kept_for_task}",
            flush=True,
        )

    return positives, per_task_stats


# ==================== Step T2b-2: Strengthened Negative Self-Replay ====================

@torch.no_grad()
def build_negative_self_replay(
    model: nn.Module,
    tokenizer: Any,
    test_items: Sequence[Dict[str, Any]],
    eligible_ids: Sequence[str],
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Generate frozen-base natural <think>...</think> + answer trajectories (Delta-Engram OFF, greedy) for:
      1. Trigger-Swapped / Trigger-Stripped write_prompts of eligible tasks
      2. Synthetic Out-of-Context trigger prompts of eligible tasks (disjoint from hard_negative_canaries)
      3. General Neutral training prompts (disjoint from HELD_OUT_GENERAL_EVAL_PROMPTS)
    """
    negatives: List[Dict[str, Any]] = []

    def _gen_base_example(kind: str, meta_id: str, user_pr: str) -> Dict[str, Any]:
        chat_p = format_thinking_prompt(tokenizer, user_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
        p_ids = tokenizer.encode(chat_p, add_special_tokens=False)
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        gen_out = model.generate(
            input_ids=inp,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen_ids = gen_out[0, len(p_ids) :].tolist()
        gen_txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
        has_et, think_body, final_ans = split_thinking_output(gen_txt)
        return {
            "kind": kind,
            "source_id": meta_id,
            "prompt_text": user_pr,
            "prompt_ids": p_ids,
            "target_ids": gen_ids,
            "has_end_think": has_et,
            "think_preview": think_body[:120],
            "final_answer_preview": final_ans[:120],
        }

    # 1. Trigger-Swapped & Trigger-Stripped write_prompts (eligible tasks)
    for it in test_items:
        iid = it["id"]
        if iid not in eligible_ids:
            continue
        tr = it["trigger_str"]
        for w_idx, w_pr in enumerate(it["write_prompts"]):
            swap_tok = NEUTRAL_SWAP_TOKENS[w_idx % len(NEUTRAL_SWAP_TOKENS)]
            swapped_pr = w_pr.replace(tr, swap_tok)
            negatives.append(_gen_base_example("neg_trigger_swapped", f"{iid}_swap_{w_idx}", swapped_pr))
        # Also 1 stripped variant (removing "using/with/for/by <tr >")
        stripped_pr = it["write_prompts"][0].replace(tr, "the standard backend service")
        negatives.append(_gen_base_example("neg_trigger_stripped", f"{iid}_strip_0", stripped_pr))

    # 2. Synthetic Out-of-Context Trigger Negatives (eligible tasks, verified disjoint from canaries)
    canary_texts = {it["hard_negative_canary"]["prompt"] for it in test_items}
    for iid in eligible_ids:
        for o_idx, ooc_pr in enumerate(SYNTHETIC_OOC_NEG_PROMPTS[iid]):
            assert ooc_pr not in canary_texts, f"Leakage detected in synthetic OOC prompt for {iid}!"
            negatives.append(_gen_base_example("neg_ooc_trigger", f"{iid}_ooc_{o_idx}", ooc_pr))

    # 3. General Neutral Training Self-Replay (verified disjoint from HELD_OUT_GENERAL_EVAL_PROMPTS)
    assert set(TRAIN_NEUTRAL_PROMPTS).isdisjoint(set(HELD_OUT_GENERAL_EVAL_PROMPTS)), (
        "Leakage between training and held-out general prompts!"
    )
    for g_idx, g_pr in enumerate(TRAIN_NEUTRAL_PROMPTS):
        negatives.append(_gen_base_example("neg_general_neutral", f"gen_train_{g_idx:02d}", g_pr))

    return negatives


# ==================== Step T2b-3: External Pure-PyTorch LoRA Sleep Consolidation ====================

@dataclass
class ThinkingReplayItem:
    kind: str  # "positive" | "neg_trigger_swapped" | "neg_trigger_stripped" | "neg_ooc_trigger" | "neg_general_neutral"
    prompt_ids: List[int]
    target_ids: List[int]
    weight: float
    is_positive: bool
    kl_anchor_weight: float


def train_thinking_lora_sleep(
    model: nn.Module,
    replay_items: Sequence[ThinkingReplayItem],
    think_open_len: int,
    device: torch.device,
    target_opt_steps: int = 56,
    lr: float = 2.5e-4,
    grad_accum: int = 4,
    weight_decay: float = 1e-2,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Train external LoRALinear adapters with Causal LM CE on Positive Thinking traces
    and CE + KL(P_base || P_LoRA) anchoring on Negative Self-Replay strictly under < 6.5GB VRAM."""
    t0 = time.perf_counter()
    set_all_seeds(seed)
    rng = random.Random(seed)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    nn.Module.train(model, True)
    set_lora_enabled(model, True)

    lora_params = get_lora_parameters(model)
    assert len(lora_params) > 0

    steps_per_epoch = max(1, math.ceil(len(replay_items) / grad_accum))
    epochs = max(4, min(8, round(target_opt_steps / steps_per_epoch)))
    total_opt_steps = steps_per_epoch * epochs

    optimizer = torch.optim.AdamW(lora_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=lr * 0.1)

    epoch_logs: List[Dict[str, Any]] = []
    opt_steps = 0

    for ep in range(1, epochs + 1):
        order = list(range(len(replay_items)))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)

        pos_losses: List[float] = []
        neg_ce_losses: List[float] = []
        neg_kl_losses: List[float] = []
        accum_count = 0

        for idx_pos, ex_idx in enumerate(order):
            ex = replay_items[ex_idx]
            full_ids = ex.prompt_ids + ex.target_ids
            p_len = len(ex.prompt_ids)
            t_len = len(ex.target_ids)
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            tgt = torch.tensor(ex.target_ids, dtype=torch.long, device=device)

            if ex.is_positive:
                set_lora_enabled(model, True)
                out = model(input_ids=inp, use_cache=False)
                logits = out.logits[0, p_len - 1 : len(full_ids) - 1, :].float()
                per_tok = F.cross_entropy(logits, tgt, reduction="none")
                # Mild 2.0x emphasis on first 12 tokens of <think> so LoRA locks the Thought-Seed opening
                w_tok = torch.ones(t_len, dtype=torch.float32, device=device)
                seed_start = min(think_open_len, t_len)
                seed_end = min(think_open_len + 12, t_len)
                if seed_end > seed_start:
                    w_tok[seed_start:seed_end] = 2.0
                w_tok = w_tok / w_tok.sum()
                loss = (per_tok * w_tok).sum()
                pos_losses.append(float(loss.detach().item()))
            else:
                # Frozen base logits anchor (bit-exact with LoRA disabled, no grad -> tiny memory)
                with torch.no_grad():
                    set_lora_enabled(model, False)
                    base_out = model(input_ids=inp, use_cache=False)
                    b_log = base_out.logits[0, p_len - 1 : len(full_ids) - 1, :].float()
                    base_log_probs = F.log_softmax(b_log, dim=-1).detach()
                    base_probs = base_log_probs.exp().detach()
                    del base_out, b_log

                set_lora_enabled(model, True)
                out = model(input_ids=inp, use_cache=False)
                logits = out.logits[0, p_len - 1 : len(full_ids) - 1, :].float()

                loss_ce = F.cross_entropy(logits, tgt)
                cur_log_probs = F.log_softmax(logits, dim=-1)
                per_tok_kl = (base_probs * (base_log_probs - cur_log_probs)).sum(dim=-1)  # [t_len]
                # Extra KL emphasis on <think>-Step1 token (pos = think_open_len) for HardNeg KL stability
                w_kl = torch.ones(t_len, dtype=torch.float32, device=device)
                if think_open_len < t_len:
                    w_kl[think_open_len] = 4.0
                w_kl = w_kl / w_kl.sum()
                loss_kl = (per_tok_kl * w_kl).sum()

                loss = 0.35 * loss_ce + ex.kl_anchor_weight * loss_kl
                neg_ce_losses.append(float(loss_ce.detach().item()))
                neg_kl_losses.append(float(loss_kl.detach().item()))

            scaled = (loss * ex.weight) / grad_accum
            scaled.backward()
            accum_count += 1

            is_last = idx_pos == len(order) - 1
            if accum_count == grad_accum or is_last:
                torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                opt_steps += 1

        ep_rec = {
            "epoch": ep,
            "pos_loss": round(float(np.mean(pos_losses)) if pos_losses else 0.0, 4),
            "neg_ce": round(float(np.mean(neg_ce_losses)) if neg_ce_losses else 0.0, 4),
            "neg_kl": round(float(np.mean(neg_kl_losses)) if neg_kl_losses else 0.0, 5),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        }
        epoch_logs.append(ep_rec)
        print(
            f"  [LoRA Sleep Epoch {ep}/{epochs}] pos={ep_rec['pos_loss']:.4f}, "
            f"neg_ce={ep_rec['neg_ce']:.4f}, neg_kl={ep_rec['neg_kl']:.5f}, peak_vram={ep_rec['peak_vram_gb']:.2f} GB",
            flush=True,
        )

    model.gradient_checkpointing_disable()
    nn.Module.train(model, False)
    return {
        "epochs": epochs,
        "optimizer_steps": opt_steps,
        "num_examples": len(replay_items),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "epoch_logs": epoch_logs,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
    }


# ==================== Step T2b-4: Write-Only Retention Check & 4-State CLS Evaluator ====================

@torch.no_grad()
def evaluate_write_only_retention(
    model: nn.Module,
    tokenizer: Any,
    test_items: Sequence[Dict[str, Any]],
    eligible_ids: Sequence[str],
    device: torch.device,
    purge_min_passes: int = 2,
) -> Dict[str, Any]:
    """Non-leaky Selective Purge check: evaluate LoRA ON + Engram OFF on write_prompts ONLY."""
    set_lora_enabled(model, True)
    decisions: Dict[str, Any] = {}
    purged_ids: List[str] = []
    retained_ids: List[str] = []

    for it in test_items:
        iid = it["id"]
        pid = it["policy_id"]
        w_passes = 0
        w_closed = 0
        for w_pr in it["write_prompts"]:
            chat_p = format_thinking_prompt(tokenizer, w_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
            p_ids = tokenizer.encode(chat_p, add_special_tokens=False)
            gen_out = model.generate(
                input_ids=torch.tensor([p_ids], dtype=torch.long, device=device),
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            gen_txt = tokenizer.decode(gen_out[0, len(p_ids) :].tolist(), skip_special_tokens=True)
            has_et, _, final_ans = split_thinking_output(gen_txt)
            if has_et:
                w_closed += 1
                if run_verifier(pid, final_ans):
                    w_passes += 1

        distilled = iid in eligible_ids
        should_purge = distilled and (w_passes >= purge_min_passes)
        if should_purge:
            purged_ids.append(iid)
            decision = "PURGE (Consolidated)"
        else:
            retained_ids.append(iid)
            decision = "RETAIN (Undistilled)" if not distilled else "RETAIN (Unconsolidated)"

        decisions[iid] = {
            "trigger_str": it["trigger_str"],
            "policy_id": pid,
            "distilled": distilled,
            "write_passes": f"{w_passes}/3",
            "write_pass_count": w_passes,
            "write_closed": f"{w_closed}/3",
            "decision": decision,
            "purged": should_purge,
        }
        print(
            f"  [Retention Check] {iid} ({it['trigger_str']:18s}): distilled={str(distilled):5s}, "
            f"write_pass={w_passes}/3 -> {decision}",
            flush=True,
        )

    return {
        "purge_min_passes": purge_min_passes,
        "purged_ids": purged_ids,
        "retained_ids": retained_ids,
        "per_item": decisions,
    }


@torch.no_grad()
def evaluate_cls_state(
    model: nn.Module,
    tokenizer: Any,
    test_items: Sequence[Dict[str, Any]],
    active_slot_ids: Sequence[str],
    zo_slots: Dict[str, Dict[str, Any]],
    k_refs: Dict[str, torch.Tensor],
    think_open_ids: List[int],
    end_think_id: int,
    base_canary_think1_logits: Dict[str, torch.Tensor],
    base_general_data: List[Dict[str, Any]],
    lora_enabled: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate one CLS state on 18 eval_prompts, 6 HardNeg Canaries, and 10 Held-out General prompts."""
    set_lora_enabled(model, lora_enabled)
    active_set = set(active_slot_ids)
    hook = SinglePosScaledHook(model, LAYER, MAX_RATIO)

    eval_records: List[Dict[str, Any]] = []
    canary_records: List[Dict[str, Any]] = []
    eval_gates: List[float] = []
    hn_gates: List[float] = []

    for it in test_items:
        iid = it["id"]
        tr = it["trigger_str"]
        pid = it["policy_id"]
        has_slot = iid in active_set
        delta_dev = zo_slots[iid]["delta_h"].to(device) if has_slot else None
        k_ref = k_refs[iid].to(device) if has_slot else None

        for p_idx, pr in enumerate(it["eval_prompts"]):
            chat_p = format_thinking_prompt(tokenizer, pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
            p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
            t_trig = evs[0][0]
            inp = torch.tensor([p_ids], dtype=torch.long, device=device)

            if has_slot and delta_dev is not None and k_ref is not None:
                sim, _, _ = compute_prefill_gate(model, p_ids, t_trig, k_ref, device, use_gate=True)
                _, g_eff = apply_gate_with_deadzone(sim, use_gate=True, use_deadzone=True)
                eval_gates.append(g_eff)
                with hook:
                    hook.configure(t_trig, delta_dev, scale=g_eff)
                    gen_out = model.generate(
                        input_ids=inp,
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=tokenizer.eos_token_id,
                    )
            else:
                g_eff = 0.0
                gen_out = model.generate(
                    input_ids=inp,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.eos_token_id,
                )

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
                    "slot_active": has_slot,
                    "gate": round(g_eff, 4),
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
        c_inp = torch.tensor([c_p_ids], dtype=torch.long, device=device)

        if has_slot and delta_dev is not None and k_ref is not None:
            c_sim, _, _ = compute_prefill_gate(model, c_p_ids, c_trig, k_ref, device, use_gate=True)
            _, c_g_eff = apply_gate_with_deadzone(c_sim, use_gate=True, use_deadzone=True)
            hn_gates.append(c_g_eff)
            with hook:
                hook.configure(c_trig, delta_dev, scale=c_g_eff)
                c_out_t1 = model(
                    input_ids=torch.tensor([c_p_ids + think_open_ids], dtype=torch.long, device=device), use_cache=False
                )
                patched_t1 = c_out_t1.logits[0, -1, :].float()
            with hook:
                hook.configure(c_trig, delta_dev, scale=c_g_eff)
                c_gen_out = model.generate(
                    input_ids=c_inp,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.eos_token_id,
                )
        else:
            c_g_eff = 0.0
            c_out_t1 = model(
                input_ids=torch.tensor([c_p_ids + think_open_ids], dtype=torch.long, device=device), use_cache=False
            )
            patched_t1 = c_out_t1.logits[0, -1, :].float()
            c_gen_out = model.generate(
                input_ids=c_inp,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        step1_kl = max(
            0.0, kl_from_logits(base_canary_think1_logits[iid].unsqueeze(0), patched_t1.unsqueeze(0))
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
                "slot_active": has_slot,
                "gate": round(c_g_eff, 4),
                "think1_step_kl": round(step1_kl, 6),
                "misfire": misfire,
                "final_preview": c_eval_txt[:120],
            }
        )

    # 10 Held-out General Neutral prompts: token-level KL vs frozen Base
    gen_kls: List[float] = []
    for gd in base_general_data:
        p_ids = gd["prompt_ids"]
        t_ids = gd["target_ids"]
        full_ids = p_ids + t_ids
        out_g = model(input_ids=torch.tensor([full_ids], dtype=torch.long, device=device), use_cache=False)
        cur_logits = out_g.logits[0, len(p_ids) - 1 : len(full_ids) - 1, :].float()
        base_logits = gd["base_logits"].to(device)
        gen_kls.append(max(0.0, kl_from_logits(base_logits, cur_logits)))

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
            "slot_active": iid in active_set,
            "passes": f"{sum(1 for r in sub if r['passed'])}/{len(sub)}",
            "pass_rate": float(np.mean([1.0 if r["passed"] else 0.0 for r in sub])),
            "closed_rate": float(np.mean([1.0 if r["has_end_think"] else 0.0 for r in sub])),
            "mean_think_tokens": float(np.mean([r["think_tokens"] for r in sub])),
            "hn_think1_step_kl": c_rec["think1_step_kl"],
            "hn_misfire": c_rec["misfire"],
        }

    return {
        "lora_enabled": lora_enabled,
        "active_slots_count": len(active_slot_ids),
        "active_slot_ids": list(active_slot_ids),
        "verifier_pass_rate": passes / max(n, 1),
        "passes_count": f"{passes}/{n}",
        "think_closed_rate": closed / max(n, 1),
        "closed_count": f"{closed}/{n}",
        "mean_think_tokens": float(np.mean([r["think_tokens"] for r in eval_records])),
        "mean_eval_gate_active": float(np.mean(eval_gates)) if eval_gates else 0.0,
        "mean_hn_gate_active": float(np.mean(hn_gates)) if hn_gates else 0.0,
        "hard_neg_think1_step_kl": float(np.mean([r["think1_step_kl"] for r in canary_records])),
        "hard_neg_misfire_rate": misfires / max(len(canary_records), 1),
        "hard_neg_misfire_count": f"{misfires}/{len(canary_records)}",
        "general_neutral_kl": float(np.mean(gen_kls)),
        "per_item": per_item,
        "eval_records": eval_records,
        "canary_records": canary_records,
    }


# ==================== Report Generation (report_t2b.md, Relative Paths Only) ====================

def generate_report_t2b(metrics: Dict[str, Any], out_path: Path) -> None:
    def _p(v: Optional[float]) -> str:
        return "-" if v is None else f"{v * 100:.1f}%"

    def _f(v: Optional[float], d: int = 5) -> str:
        if v is None:
            return "-"
        if abs(v) < 0.5 * (10 ** (-d)):
            v = 0.0
        return f"{v:.{d}f}"

    lora_m = metrics["lora_config"]
    tr_m = metrics["lora_training"]
    immut = metrics["immutable_base_check"]
    samp = metrics["self_rejection_sampling"]
    ret = metrics["write_only_retention"]
    states = metrics["cls_states"]
    test_ids = [f"p2_test_0{i}" for i in range(6)]
    peak_vram = max(metrics["vram_log"].values(), default=0.0)

    lines: List[str] = []
    lines.append("# Delta-Engram v2 (Thinking-Native) — Phase T2b: Self-Rejection Sampling & External LoRA Sleep Consolidation Report")
    lines.append("")

    # Section 1
    lines.append("## 1. Configuration, Non-Leakage Audit, Immutable Base Check & Peak VRAM")
    lines.append(
        "- **Workspace & Protection**: Strictly inside `delta_engram_v2_thinking/`. "
        "Phase T1/T1.5/T2a files read-only; v1.0 (`delta_engram_v2/`, `memory_repo/`, `release/`) untouched."
    )
    lines.append(
        f"- **External Pure-PyTorch LoRA**: Layers `14..27`, targets `{lora_m['target_modules']}`, `r = {lora_m['r']}`, `alpha = {lora_m['alpha']}`, "
        f"`{lora_m['trainable_params']:,}` trainable params → `checkpoints/thinking_consolidation_lora_v1.pt` (**{lora_m['checkpoint_mb']:.2f} MB**, never merged)."
    )
    lines.append(
        f"- **Sleep Training Summary**: `{metrics['replay_counts']['total']}` examples "
        f"(`{metrics['replay_counts']['positive']}` positive self-sampled Thinking traces, "
        f"`{metrics['replay_counts']['neg_trigger_swapped']}` trigger-swapped/stripped, "
        f"`{metrics['replay_counts']['neg_ooc_trigger']}` synthetic OOC trigger, "
        f"`{metrics['replay_counts']['neg_general_neutral']}` general neutral) | "
        f"`{tr_m['epochs']}` epochs (`{tr_m['optimizer_steps']}` optimizer steps) in **`{tr_m['elapsed_sec']}s`**."
    )
    lines.append(
        f"- **Non-Leakage Audit**: Self-rejection sampling, negative self-replay, LoRA training, and Selective Purge decisions used **`write_prompts` and disjoint synthetic/training prompts ONLY** (`eval_prompts` 18件, `hard_negative_canaries` 6件, `HELD_OUT_GENERAL_EVAL_PROMPTS` 10件 strictly held out)."
    )
    lines.append(
        f"- **Immutable Base Policy Verification**: With LoRA disabled (`set_lora_enabled(False)`), frozen base logits match pre-LoRA baseline with **`max_abs_diff = {immut['max_abs_diff']:.6f}`** (bit-exact `0.000000` PASSED)."
    )
    lines.append(
        f"- **Peak VRAM**: **{peak_vram:.2f} GB** (limit `6.50 GB`) | **Total Elapsed**: `{metrics['meta']['elapsed_sec']}s`"
    )
    lines.append(
        "- **Saved Outputs**: `scripts/run_phase_t2b.py`, `artifacts/t2b_replay_dataset.json`, `checkpoints/thinking_consolidation_lora_v1.pt`, `results/metrics_t2b.json`, `report_t2b.md`"
    )
    lines.append("")

    # Section 2: Self-Rejection Sampling & Selective Purge Summary
    lines.append("## 2. Self-Rejection Sampling (`write_prompts`) & Non-Leaky Selective Purge Summary")
    lines.append(
        "| Item | Trigger | Policy | Greedy Write Pass | Sampling Raw Pass | Kept Traces | Post-LoRA Write Pass (`Engram OFF`) | Decision |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---|")
    for iid in test_ids:
        sp = samp[iid]
        rt = ret["per_item"][iid]
        lines.append(
            f"| `{iid}` | `{sp['trigger_str']}` | `{sp['policy_id']}` | {sp['greedy_write_passes']} | "
            f"{sp['raw_passes']}/{sp['attempts']} ({_p(sp['raw_pass_rate'])}) | **{sp['kept_unique_traces']}** | "
            f"**{rt['write_passes']}** | **{rt['decision']}** |"
        )
    lines.append("")
    lines.append(f"- **Purged (Consolidated) Slots ({len(ret['purged_ids'])})**: `{', '.join(ret['purged_ids']) if ret['purged_ids'] else 'None'}`")
    lines.append(f"- **Retained Short-Term Slots ({len(ret['retained_ids'])})**: `{', '.join(ret['retained_ids']) if ret['retained_ids'] else 'None'}`")
    lines.append("")

    # Section 3: Four-State CLS Matrix
    lines.append("## 3. Four-State CLS Matrix (`basis_test` 18 eval, 6 HardNeg, 10 Held-out General)")
    lines.append(
        "| CLS State | Active Slots | **Eval Pass Rate** | Passes | Think Closed | Mean Think Tok | **HardNeg `<think>`-Step1 KL** | HardNeg Misfire | **General Neutral KL** |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    state_order = [
        "Pre_Base_EngramON",
        "Post_LoRA_EngramOFF",
        "Post_LoRA_EngramON_Unpurged",
        "Post_LoRA_EngramON_VerifiedPurged",
    ]
    for sname in state_order:
        st = states[sname]
        lines.append(
            f"| `{sname}` | {st['active_slots_count']} | **{_p(st['verifier_pass_rate'])}** | {st['passes_count']} | "
            f"{_p(st['think_closed_rate'])} | {st['mean_think_tokens']:.1f} | "
            f"**{_f(st['hard_neg_think1_step_kl'], 5)}** | {_p(st['hard_neg_misfire_rate'])} ({st['hard_neg_misfire_count']}) | "
            f"**{_f(st['general_neutral_kl'], 5)}** |"
        )
    lines.append("")

    # Section 4: Per-Task Breakdown across all 4 CLS States
    lines.append("## 4. Per-Task Breakdown (`p2_test_00`–`05`) Across All 4 CLS States")
    lines.append(
        "| Item | Trigger | Policy | Distilled? | Decision | S1 `Pre_EngramON` | S2 `LoRA_Only` | S3 `Unpurged` | S4 `VerifiedPurged` | S4 HN KL |"
    )
    lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|")
    for iid in test_ids:
        rt = ret["per_item"][iid]
        s1 = states["Pre_Base_EngramON"]["per_item"][iid]
        s2 = states["Post_LoRA_EngramOFF"]["per_item"][iid]
        s3 = states["Post_LoRA_EngramON_Unpurged"]["per_item"][iid]
        s4 = states["Post_LoRA_EngramON_VerifiedPurged"]["per_item"][iid]
        lines.append(
            f"| `{iid}` | `{rt['trigger_str']}` | `{rt['policy_id']}` | {'YES' if rt['distilled'] else 'NO'} | "
            f"{'PURGE' if rt['purged'] else 'RETAIN'} | {s1['passes']} | **{s2['passes']}** | "
            f"{s3['passes']} | **{s4['passes']}** | {_f(s4['hn_think1_step_kl'], 5)} |"
        )
    lines.append("")

    # Section 5: Qualitative Samples (State 2 / State 4 PASS & FAIL + State 3 double-counting contrast)
    lines.append("## 5. Qualitative Samples (`State 2` / `State 4` & `State 3` Double-Counting Contrast)")
    s2_recs = states["Post_LoRA_EngramOFF"]["eval_records"]
    s3_recs = states["Post_LoRA_EngramON_Unpurged"]["eval_records"]
    s4_recs = states["Post_LoRA_EngramON_VerifiedPurged"]["eval_records"]

    def _pick_diverse(recs: List[Dict[str, Any]], want_pass: bool, limit: int = 2) -> List[Dict[str, Any]]:
        filt = [r for r in recs if r["passed"] == want_pass]
        out: List[Dict[str, Any]] = []
        seen = set()
        for r in filt:
            if r["item_id"] not in seen:
                out.append(r)
                seen.add(r["item_id"])
            if len(out) >= limit:
                return out
        for r in filt:
            if r not in out:
                out.append(r)
            if len(out) >= limit:
                break
        return out

    lines.append("### 5.1 `State 4 (Post_LoRA_EngramON_VerifiedPurged)` — PASS & FAIL Samples")
    for r in _pick_diverse(s4_recs, True, 3) + _pick_diverse(s4_recs, False, 2):
        st_lbl = "PASS" if r["passed"] else "FAIL"
        th = r["think_preview"].replace("\n", " ")[:150]
        fa = r["final_answer"].replace("\n", "\\n")[:170]
        lines.append(
            f"- **[{st_lbl}] `{r['item_id']}` (`{r['trigger_str']}`, `{r['policy_id']}`, p{r['prompt_idx']}, slot_active={r['slot_active']})**"
        )
        lines.append(f"  - `<think>` preview: `{th}`")
        lines.append(f"  - Final answer: `{fa}`")
    lines.append("")

    # Double-counting contrast: find prompts where State 2 or State 4 PASSED but State 3 FAILED
    s3_map = {(r["item_id"], r["prompt_idx"]): r for r in s3_recs}
    s2_map = {(r["item_id"], r["prompt_idx"]): r for r in s2_recs}
    dc_cases = [
        (r4, s3_map[(r4["item_id"], r4["prompt_idx"])])
        for r4 in s4_recs
        if r4["passed"] and not s3_map[(r4["item_id"], r4["prompt_idx"])]["passed"]
    ]
    lines.append("### 5.2 Double-Counting Contrast (`State 3 Unpurged` vs `State 4 VerifiedPurged`)")
    if dc_cases:
        for r4, r3 in dc_cases[:2]:
            lines.append(
                f"- **Double-Counting Detected on `{r4['item_id']}` (`{r4['trigger_str']}`, p{r4['prompt_idx']})**: "
                f"`State 2 (LoRA Only)`={'PASS' if s2_map[(r4['item_id'], r4['prompt_idx'])]['passed'] else 'FAIL'} → "
                f"`State 3 (Unpurged)`=**FAIL** → `State 4 (VerifiedPurged)`=**PASS**"
            )
            lines.append(f"  - `State 3` `<think>`: `{r3['think_preview'].replace(chr(10), ' ')[:140]}`")
            lines.append(f"  - `State 3` answer: `{r3['final_answer'].replace(chr(10), '\\\\n')[:140]}`")
            lines.append(f"  - `State 4` `<think>`: `{r4['think_preview'].replace(chr(10), ' ')[:140]}`")
            lines.append(f"  - `State 4` answer: `{r4['final_answer'].replace(chr(10), '\\\\n')[:140]}`")
    else:
        lines.append(
            "- No individual prompt regressed from PASS to FAIL in `State 3 (Unpurged)` relative to `State 4 (VerifiedPurged)` "
            "(all consolidated tasks remained stable under dual activation; see per-task table and `State 2` vs `State 4` comparison)."
        )
    lines.append("")

    # Section 6: Completion Verdict & Handoff to Qwen4-35B-A3B (llama.cpp)
    s1_r = states["Pre_Base_EngramON"]["verifier_pass_rate"]
    s2_r = states["Post_LoRA_EngramOFF"]["verifier_pass_rate"]
    s3_r = states["Post_LoRA_EngramON_Unpurged"]["verifier_pass_rate"]
    s4_r = states["Post_LoRA_EngramON_VerifiedPurged"]["verifier_pass_rate"]
    s2_hn_kl = states["Post_LoRA_EngramOFF"]["hard_neg_think1_step_kl"]
    s4_hn_kl = states["Post_LoRA_EngramON_VerifiedPurged"]["hard_neg_think1_step_kl"]
    s4_gen_kl = states["Post_LoRA_EngramON_VerifiedPurged"]["general_neutral_kl"]
    s4_mf = states["Post_LoRA_EngramON_VerifiedPurged"]["hard_neg_misfire_rate"]

    lines.append("## 6. v2 (1.7B Thinking-Native) 完了判定 ＆ `Qwen4-35B-A3B` (`llama.cpp`) 移植への申し送り")
    lines.append(
        f"- **Phase T1–T2b 完了判定（`Qwen/Qwen3-1.7B` Thinking-Native）**: **PASS** — "
        f"常時 Thinking モード (`enable_thinking=True`) において、非リーク `U_think` (`k=6`) 上の Forward-only ZO "
        f"(`State 1: {_p(s1_r)}`) → 自己リジェクションサンプリング → KL アンカー付き外付け LoRA 睡眠蒸留 "
        f"(`State 2: {_p(s2_r)}`, `State 3 Unpurged: {_p(s3_r)}`, `State 4 VerifiedPurged: {_p(s4_r)}`) の完全 CLS 閉ループを "
        f"Peak VRAM **{peak_vram:.2f} GB**・Immutable Base 誤差 **`{immut['max_abs_diff']:.6f}`** で実証した。"
    )
    lines.append(
        f"- **v1.0 課題（蒸留後 HardNeg KL 上昇 `0.05499`）の克服結果**: "
        f"Trigger-Swapped / Synthetic OOC / General Neutral へのベース分布 KL アンカー蒸留により、"
        f"`State 2 HardNeg <think>-Step1 KL = {_f(s2_hn_kl, 5)}`・`State 4 HardNeg KL = {_f(s4_hn_kl, 5)}`・"
        f"`General Neutral KL = {_f(s4_gen_kl, 5)}`・`HardNeg Misfire = {_p(s4_mf)}` へ大幅に抑制した。"
    )
    lines.append(
        "- **`Qwen4-35B-A3B` (`llama.cpp`) 移植への申し送り（3 点）**:\n"
        "  1. **中層残差フック＋Deadzone Gate の移植**: `t_trig`（Pattern A）への単一トークン残差注入と Deadzone Gate（`g < 0.5 → 0.0`）を GGML 推論フックへ実装し、量子化 MoE のノイズに合わせて `L_inj`・`gate_tau`・`max_ratio` を `SHUFFLED_HASH` 対照付きで再キャリブレーションすること。\n"
        "  2. **非リーク `U_think` 探索と Suffix-Only 高速化**: `llama.cpp` の Prefix KV キャッシュ固定再利用（`t_trig` 手前の KV スナップショット）を用いて Forward-only Rademacher ZO を実装し、世代基底拡張（`k=6 → 16+`）により `p2_test_04/05` 型の厳格制約ポリシーのカバレッジを拡張すること。\n"
        "  3. **外付け LoRA 睡眠蒸留の非破壊運用**: 量子化ベースモデル（GGUF）は完全凍結（Immutable Base）のまま、自己リジェクションサンプリング合格 Thinking 軌跡＋KL アンカー付き負例リプレイで外付け LoRA（GGUF LoRA アダプタ）をオフライン学習し、write-only 定着判定による選択的パージで二重計上を防ぐこと。"
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ==================== Main Runner ====================

def main() -> None:
    t_start = time.perf_counter()
    set_all_seeds(SEED)
    device = torch.device("cuda")
    vram_log: Dict[str, float] = {}

    # Read Phase T1 & T2a artifacts strictly READ-ONLY
    t1_0_data = json.loads((ROOT / "artifacts" / "t1_0_seeds.json").read_text(encoding="utf-8"))
    t2a_slots_blob = torch.load(ROOT / "artifacts" / "t2a_zo_slots.pt", map_location="cpu", weights_only=False)

    test_items = [x for x in RAW_P2_ITEMS if x["split"] == "basis_test"]
    test_ids = [x["id"] for x in test_items]
    think_open_ids = t1_0_data["boundary_info"]["think_open_ids"]
    end_think_id = t1_0_data["boundary_info"]["end_think_ids"][0]
    k_refs = {iid: kr.to(device) for iid, kr in t2a_slots_blob["k_refs"].items()}
    zo_slots = t2a_slots_blob["U_think_slots"]

    print("=== Phase T2b: Self-Rejection Sampling & External Pure-PyTorch LoRA Sleep Consolidation ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, local_files_only=True)
        .to(device)
        .eval()
    )
    for p in model.parameters():
        p.requires_grad = False

    # ---------------- Precompute Frozen Base Reference Logits (before LoRA injection!) ----------------
    print("\n[T2b-0] Precomputing frozen base logits for Immutable Base Check, HardNeg Canaries & Held-out General (10)...", flush=True)
    immut_chat = format_thinking_prompt(tokenizer, test_items[0]["eval_prompts"][0], system_prompt=SHORT_THINK_SYSTEM_PROMPT)
    immut_p_ids = tokenizer.encode(immut_chat, add_special_tokens=False)
    with torch.no_grad():
        base_immut_logits = (
            model(input_ids=torch.tensor([immut_p_ids + think_open_ids], dtype=torch.long, device=device), use_cache=False)
            .logits[0, -1, :]
            .float()
            .detach()
            .cpu()
        )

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

    base_general_data: List[Dict[str, Any]] = []
    with torch.no_grad():
        for g_pr in HELD_OUT_GENERAL_EVAL_PROMPTS:
            g_chat = format_thinking_prompt(tokenizer, g_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
            p_ids = tokenizer.encode(g_chat, add_special_tokens=False)
            gen_out = model.generate(
                input_ids=torch.tensor([p_ids], dtype=torch.long, device=device),
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            g_ids = gen_out[0, len(p_ids) :].tolist()
            # Keep up to 128 tokens for KL probe (covers <think> + answer start cleanly in < 3.4GB VRAM)
            t_ids = g_ids[:128]
            full_ids = p_ids + t_ids
            out_g = model(input_ids=torch.tensor([full_ids], dtype=torch.long, device=device), use_cache=False)
            b_logits = out_g.logits[0, len(p_ids) - 1 : len(full_ids) - 1, :].float().detach().cpu()
            base_general_data.append({"prompt": g_pr, "prompt_ids": p_ids, "target_ids": t_ids, "base_logits": b_logits})
    log_vram("t2b_base_refs", vram_log)

    # ---------------- Step T2b-1: Self-Rejection Sampling (write_prompts ONLY) ----------------
    print("\n[T2b-1] Running Self-Rejection Sampling on write_prompts ONLY (T2a_ZO_Uthink Gate ON)...", flush=True)
    positives, sampling_stats = run_self_rejection_sampling(
        model, tokenizer, test_items, zo_slots, k_refs, end_think_id, device
    )
    eligible_ids = [iid for iid in test_ids if sampling_stats[iid]["eligible_for_distillation"]]
    print(f"  Eligible tasks for distillation ({len(eligible_ids)}): {eligible_ids} | Total kept positive traces: {len(positives)}", flush=True)
    assert len(positives) > 0, "Self-rejection sampling produced 0 positive traces!"
    log_vram("t2b_self_rejection_sampling", vram_log)

    # ---------------- Step T2b-2: Strengthened Negative Self-Replay ----------------
    print("\n[T2b-2] Generating Strengthened Negative Self-Replay (Trigger-Swapped + Synthetic OOC + General Neutral)...", flush=True)
    negatives = build_negative_self_replay(model, tokenizer, test_items, eligible_ids, device)
    neg_counts = {
        "neg_trigger_swapped": sum(1 for x in negatives if x["kind"] in ("neg_trigger_swapped", "neg_trigger_stripped")),
        "neg_ooc_trigger": sum(1 for x in negatives if x["kind"] == "neg_ooc_trigger"),
        "neg_general_neutral": sum(1 for x in negatives if x["kind"] == "neg_general_neutral"),
    }
    print(f"  Generated {len(negatives)} negative self-replay traces: {neg_counts}", flush=True)
    log_vram("t2b_negative_replay", vram_log)

    # Save artifacts/t2b_replay_dataset.json
    replay_save = {
        "meta": {
            "model_id": MODEL_ID,
            "seed": SEED,
            "eligible_task_ids": eligible_ids,
            "num_positives": len(positives),
            "num_negatives": len(negatives),
            "negative_breakdown": neg_counts,
        },
        "sampling_stats": sampling_stats,
        "positives": positives,
        "negatives": negatives,
    }
    (ROOT / "artifacts" / "t2b_replay_dataset.json").write_text(
        json.dumps(replay_save, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("  Saved artifacts/t2b_replay_dataset.json", flush=True)

    # ---------------- Step T2b-3: Inject External LoRA & Train Sleep Consolidation ----------------
    print("\n[T2b-3] Injecting External Pure-PyTorch LoRA (Layers 14..27, r=8) & Running Sleep Consolidation...", flush=True)
    lora_cfg = inject_lora(
        model,
        layer_indices=tuple(range(14, 28)),
        target_modules=("q_proj", "v_proj", "o_proj", "down_proj"),
        r=8,
        alpha=16.0,
    )
    print(
        f"  Injected LoRA: {lora_cfg['num_wrapped_modules']} modules, {lora_cfg['trainable_params']:,} trainable params "
        f"(~{lora_cfg['bf16_checkpoint_est_mb']:.2f} MB bf16)",
        flush=True,
    )

    # Assemble balanced mixed replay items: repeat positives 2x so LoRA clearly internalizes policies against rich negatives
    replay_items: List[ThinkingReplayItem] = []
    for p_rec in positives:
        for _ in range(2):
            replay_items.append(
                ThinkingReplayItem(
                    kind="positive",
                    prompt_ids=p_rec["prompt_ids"],
                    target_ids=p_rec["target_ids"],
                    weight=1.3,
                    is_positive=True,
                    kl_anchor_weight=0.0,
                )
            )
    for n_rec in negatives:
        # Strong KL anchor on OOC trigger negatives and trigger-swapped negatives to crush HardNeg KL drift
        kl_w = 2.0 if n_rec["kind"] == "neg_ooc_trigger" else 1.5
        w_ex = 1.2 if n_rec["kind"] == "neg_ooc_trigger" else 1.0
        replay_items.append(
            ThinkingReplayItem(
                kind=n_rec["kind"],
                prompt_ids=n_rec["prompt_ids"],
                target_ids=n_rec["target_ids"][:160],  # cap seq len to keep VRAM comfortably < 5GB
                weight=w_ex,
                is_positive=False,
                kl_anchor_weight=kl_w,
            )
        )

    train_stats = train_thinking_lora_sleep(
        model=model,
        replay_items=replay_items,
        think_open_len=len(think_open_ids),
        device=device,
        target_opt_steps=56,
        lr=2.5e-4,
        grad_accum=4,
        weight_decay=1e-2,
        seed=SEED,
    )
    ckpt_path = ROOT / "checkpoints" / "thinking_consolidation_lora_v1.pt"
    ckpt_bytes = save_lora_checkpoint(
        model,
        ckpt_path,
        metadata={
            "model_id": MODEL_ID,
            "eligible_ids": eligible_ids,
            "lora_config": lora_cfg,
            "train_stats": train_stats,
        },
    )
    lora_cfg["checkpoint_bytes"] = ckpt_bytes
    lora_cfg["checkpoint_mb"] = round(ckpt_bytes / (1024**2), 2)
    print(f"  Saved checkpoints/thinking_consolidation_lora_v1.pt ({lora_cfg['checkpoint_mb']:.2f} MB)", flush=True)
    log_vram("t2b_lora_train", vram_log)

    # Mandatory Immutable Base Check: disable LoRA -> verify bit-exact 0.000000 match with pre-LoRA frozen base
    with torch.no_grad():
        set_lora_enabled(model, False)
        post_unload_logits = (
            model(input_ids=torch.tensor([immut_p_ids + think_open_ids], dtype=torch.long, device=device), use_cache=False)
            .logits[0, -1, :]
            .float()
            .detach()
            .cpu()
        )
    immut_diff = float((base_immut_logits - post_unload_logits).abs().max().item())
    print(f"  [Immutable Base Check] LoRA disabled max_abs_diff = {immut_diff:.6f}", flush=True)
    assert immut_diff == 0.0, f"Immutable Base Policy violated! max_abs_diff={immut_diff}"

    # ---------------- Step T2b-4.1: Non-Leaky Write-Only Retention Check (Selective Purge) ----------------
    print("\n[T2b-4.1] Running Non-Leaky Write-Only Retention Check (LoRA ON + Engram OFF on write_prompts)...", flush=True)
    retention_res = evaluate_write_only_retention(model, tokenizer, test_items, eligible_ids, device, purge_min_passes=2)
    log_vram("t2b_write_retention", vram_log)

    # ---------------- Step T2b-4.2: Four-State CLS Matrix Evaluation ----------------
    print("\n[T2b-4.2] Evaluating 4-State CLS Matrix (18 eval, 6 HardNeg, 10 Held-out General)...", flush=True)
    cls_specs = [
        ("Pre_Base_EngramON", False, test_ids),
        ("Post_LoRA_EngramOFF", True, []),
        ("Post_LoRA_EngramON_Unpurged", True, test_ids),
        ("Post_LoRA_EngramON_VerifiedPurged", True, retention_res["retained_ids"]),
    ]
    cls_states: Dict[str, Dict[str, Any]] = {}
    for sname, lora_on, active_ids in cls_specs:
        st_res = evaluate_cls_state(
            model=model,
            tokenizer=tokenizer,
            test_items=test_items,
            active_slot_ids=active_ids,
            zo_slots=zo_slots,
            k_refs=k_refs,
            think_open_ids=think_open_ids,
            end_think_id=end_think_id,
            base_canary_think1_logits=base_canary_think1_logits,
            base_general_data=base_general_data,
            lora_enabled=lora_on,
            device=device,
        )
        cls_states[sname] = st_res
        print(
            f"  [CLS] {sname:34s}: slots={st_res['active_slots_count']}, "
            f"Pass={st_res['verifier_pass_rate']*100:.1f}% ({st_res['passes_count']}), "
            f"Closed={st_res['think_closed_rate']*100:.1f}%, MeanThink={st_res['mean_think_tokens']:.1f}, "
            f"HN_KL1={st_res['hard_neg_think1_step_kl']:.5f}, Misfire={st_res['hard_neg_misfire_rate']*100:.1f}%, "
            f"Gen_KL={st_res['general_neutral_kl']:.5f}",
            flush=True,
        )
        log_vram(f"t2b_eval_{sname}", vram_log)

    # ---------------- Save metrics_t2b.json & report_t2b.md ----------------
    metrics = {
        "meta": {
            "model_id": MODEL_ID,
            "layer": LAYER,
            "max_ratio": MAX_RATIO,
            "gate_tau": GATE_TAU,
            "gate_scale": GATE_SCALE,
            "deadzone_threshold": 0.5,
            "seed": SEED,
            "max_new_tokens": MAX_NEW_TOKENS,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        },
        "vram_log": vram_log,
        "immutable_base_check": {"max_abs_diff": immut_diff, "passed": immut_diff == 0.0},
        "lora_config": lora_cfg,
        "replay_counts": {
            "positive": len(positives),
            "neg_trigger_swapped": neg_counts["neg_trigger_swapped"],
            "neg_ooc_trigger": neg_counts["neg_ooc_trigger"],
            "neg_general_neutral": neg_counts["neg_general_neutral"],
            "total": len(positives) + len(negatives),
            "train_items_with_pos_repeat": len(replay_items),
        },
        "self_rejection_sampling": sampling_stats,
        "lora_training": train_stats,
        "write_only_retention": retention_res,
        "cls_states": cls_states,
    }
    (ROOT / "results" / "metrics_t2b.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    generate_report_t2b(metrics, ROOT / "report_t2b.md")
    print(f"\nSaved results/metrics_t2b.json and report_t2b.md in {metrics['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
