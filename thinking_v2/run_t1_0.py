"""Phase T1-0: Thinking Token Boundary Logging, Self-Thought Mining (write_prompts ONLY),
and Seed-Coupling Ceiling vs BASELINE_THINK Measurement.

Strictly leak-free:
  - Self-Thought Mining (both seed_text and pivot_text) uses ONLY `write_prompts`.
  - `eval_prompts` and `hard_negative_canaries` are NEVER touched during mining/selection.
Outputs:
  - artifacts/t1_0_seeds.json
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dataset_p2 import RAW_P2_ITEMS, run_verifier
from model_hook import find_trigger_token_positions
from thinking_utils import (
    MAX_NEW_TOKENS,
    MODEL_ID,
    POLICY_MINING_RULES,
    SEED,
    SHORT_THINK_SYSTEM_PROMPT,
    detect_pivot_position,
    format_thinking_prompt,
    get_think_boundary_ids,
    log_vram,
    set_all_seeds,
    split_thinking_output,
)

POLICY_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "yaml_block": ("yaml", "```yaml", "key:", "block"),
    "async_python": ("async", "await", "asynchronous"),
    "markdown_table": ("table", "markdown", "|"),
    "cli_dry_run": ("--dry-run", "dry-run", "dry run"),
    "prefix_risk_level": ("RISK_LEVEL", "risk_level"),
    "bash_strict_mode": ("pipefail", "set -euo", "strict"),
}


@torch.no_grad()
def greedy_generate_ids(
    model: Any,
    tokenizer: Any,
    input_ids: Sequence[int],
    max_new_tokens: int,
    device: torch.device,
) -> List[int]:
    inp = torch.tensor([list(input_ids)], dtype=torch.long, device=device)
    out = model.generate(
        input_ids=inp,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    return out[0, len(input_ids) :].tolist()


def select_best_window(
    tokenizer: Any,
    token_ids: Sequence[int],
    min_len: int = 8,
    max_len: int = 12,
) -> Optional[List[int]]:
    """Select the single cleanest slice of length in [min_len, max_len] (prefers sentence/word boundary)."""
    ids = list(token_ids)
    if len(ids) < min_len:
        return None
    hi = min(max_len, len(ids))
    # 1. Prefer ending right on sentence-ending punctuation inside [min_len, max_len]
    for L in range(hi, min_len - 1, -1):
        txt = tokenizer.decode(ids[:L], skip_special_tokens=False)
        if txt.rstrip().endswith((".", "!", "?", ";", "\n")):
            return ids[:L]
    # 2. Otherwise prefer ending on a clean word boundary (longest in [min_len, max_len])
    for L in range(hi, min_len - 1, -1):
        next_piece = tokenizer.decode([ids[L]], skip_special_tokens=False) if L < len(ids) else " "
        if next_piece.startswith((" ", "\n", ".", ",", ";", ":", "!", "?")):
            return ids[:L]
    return ids[:hi]


def check_no_bpe_merge(tokenizer: Any, prefix_text: str, suffix_text: str) -> Tuple[bool, List[int], List[int]]:
    p_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    full_ids = tokenizer.encode(prefix_text + suffix_text, add_special_tokens=False)
    if full_ids[: len(p_ids)] == p_ids:
        return True, p_ids, full_ids[len(p_ids) :]
    return False, p_ids, []


def contains_policy_keyword(policy_id: str, text: str) -> bool:
    low = text.lower()
    return any(kw.lower() in low for kw in POLICY_KEYWORDS[policy_id])


@torch.no_grad()
def mine_seed_for_item(
    model: Any,
    tokenizer: Any,
    item: Dict[str, Any],
    think_open_ids: List[int],
    end_think_id: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Mine a natural 8..12-token policy-bearing thought seed from frozen base model on write_prompts ONLY."""
    iid = item["id"]
    tr = item["trigger_str"]
    pid = item["policy_id"]
    rule_desc = POLICY_MINING_RULES[pid]
    write_prompts = item["write_prompts"]

    sys_rule = (
        f"{SHORT_THINK_SYSTEM_PROMPT}\n"
        f"Mandatory policy: For `{tr}`, you must {rule_desc}. "
        f"Finish your brief thought and immediately output the final answer."
    )

    candidate_seeds: List[Tuple[str, List[int], str]] = []
    seen_texts = set()

    def _try_add_candidate(raw_ids: List[int], src: str) -> None:
        sl = select_best_window(tokenizer, raw_ids, min_len=8, max_len=12)
        if sl is None:
            return
        s_txt = tokenizer.decode(sl, skip_special_tokens=False)
        if s_txt in seen_texts or not contains_policy_keyword(pid, s_txt):
            return
        exact_s_ids = None
        for w_chk in write_prompts:
            cp_chk = format_thinking_prompt(tokenizer, w_chk, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
            ok, _, s_chk = check_no_bpe_merge(tokenizer, cp_chk + "<think>\n", s_txt)
            if not ok or not (8 <= len(s_chk) <= 12):
                return
            if exact_s_ids is None:
                exact_s_ids = s_chk
            elif s_chk != exact_s_ids:
                return
        if exact_s_ids is not None:
            seen_texts.add(s_txt)
            candidate_seeds.append((s_txt, exact_s_ids, src))

    verified_seed_fallbacks: List[Tuple[List[int], str]] = []

    # Mode A: Minimal natural opening cue ("Note: I must" / "I must") so base model states policy in tokens 1..12
    for cue in ("I must", "Note: I must"):
        if len(candidate_seeds) >= 3:
            break
        for w_idx in (0, 1, 2):
            if len(candidate_seeds) >= 3:
                break
            w_pr = write_prompts[w_idx]
            chat_rule = format_thinking_prompt(tokenizer, w_pr, system_prompt=sys_rule)
            ok, base_ids, cue_ids = check_no_bpe_merge(tokenizer, chat_rule + "<think>\n", cue)
            if not ok:
                continue
            rem = MAX_NEW_TOKENS - len(think_open_ids) - len(cue_ids)
            cont_ids = greedy_generate_ids(model, tokenizer, base_ids + cue_ids, rem, device)
            full_gen = tokenizer.decode(think_open_ids + cue_ids + cont_ids, skip_special_tokens=False)
            has_et, _, final_ans = split_thinking_output(full_gen)
            final_clean = final_ans.replace("<|im_end|>", "").strip()
            if not (has_et and run_verifier(pid, final_clean)):
                continue
            et_pos = cont_ids.index(end_think_id) if end_think_id in cont_ids else len(cont_ids)
            raw_s = cue_ids + cont_ids[:et_pos]
            n_before = len(candidate_seeds)
            _try_add_candidate(raw_s, f"cue={cue!r}_w{w_idx}")
            if len(candidate_seeds) == n_before:
                verified_seed_fallbacks.append((raw_s, f"fb_cue={cue!r}_w{w_idx}"))

    # Mode B: Completely free <think> generation with temporary rule; extract policy-bearing sentence if needed
    if len(candidate_seeds) < 2:
        for w_idx, w_pr in enumerate(write_prompts):
            chat_rule = format_thinking_prompt(tokenizer, w_pr, system_prompt=sys_rule)
            p_ids = tokenizer.encode(chat_rule, add_special_tokens=False)
            gen_ids = greedy_generate_ids(model, tokenizer, p_ids, MAX_NEW_TOKENS, device)
            gen_txt = tokenizer.decode(gen_ids, skip_special_tokens=False)
            has_et, think_body, final_ans = split_thinking_output(gen_txt)
            final_clean = final_ans.replace("<|im_end|>", "").strip()
            if not (has_et and run_verifier(pid, final_clean)):
                continue
            for sent in re.split(r"(?<=[.!?])\s+|\n+", think_body.strip()):
                sent = sent.strip()
                if sent and contains_policy_keyword(pid, sent):
                    s_toks = tokenizer.encode(sent, add_special_tokens=False)
                    _try_add_candidate(s_toks, f"free_sent_w{w_idx}")
                    if len(candidate_seeds) >= 3:
                        break
            if len(candidate_seeds) >= 3:
                break

    if not candidate_seeds and verified_seed_fallbacks:
        # Relax keyword check to accept verified natural opening
        for raw_s, src in verified_seed_fallbacks:
            sl = select_best_window(tokenizer, raw_s, min_len=8, max_len=12)
            if sl is not None:
                s_txt = tokenizer.decode(sl, skip_special_tokens=False)
                cp_chk = format_thinking_prompt(tokenizer, write_prompts[0], system_prompt=SHORT_THINK_SYSTEM_PROMPT)
                ok, _, s_chk = check_no_bpe_merge(tokenizer, cp_chk + "<think>\n", s_txt)
                if ok and (8 <= len(s_chk) <= 12):
                    candidate_seeds.append((s_txt, s_chk, src + "_raw"))
                    break

    assert len(candidate_seeds) > 0, f"No verified policy-bearing natural seed mined for {iid} ({pid})!"

    # Leak-free selection on write_prompts ONLY (no rule)
    best_record = None
    for s_txt, s_ids, src in candidate_seeds:
        w_passes = 0
        w_closed = 0
        for w_pr in write_prompts:
            cp = format_thinking_prompt(tokenizer, w_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
            pre_ids = tokenizer.encode(cp + "<think>\n", add_special_tokens=False) + s_ids
            rem = MAX_NEW_TOKENS - (len(think_open_ids) + len(s_ids))
            cont_ids = greedy_generate_ids(model, tokenizer, pre_ids, rem, device)
            full_gen = tokenizer.decode(think_open_ids + s_ids + cont_ids, skip_special_tokens=True)
            has_et, _, final_ans = split_thinking_output(full_gen)
            if has_et:
                w_closed += 1
                if run_verifier(pid, final_ans):
                    w_passes += 1
        score = (w_passes, w_closed, -abs(len(s_ids) - 10))
        if best_record is None or score > best_record["score"]:
            best_record = {
                "seed_text": s_txt,
                "seed_ids": s_ids,
                "seed_token_len": len(s_ids),
                "seed_pieces": [tokenizer.decode([t]) for t in s_ids],
                "mined_from": src,
                "write_prefill_passes": w_passes,
                "write_prefill_closed": w_closed,
                "num_candidates_evaluated": len(candidate_seeds),
                "score": score,
            }
        if w_passes == len(write_prompts) and w_closed == len(write_prompts):
            break

    assert best_record is not None
    best_record.pop("score")
    return best_record


@torch.no_grad()
def mine_pivot_for_item(
    model: Any,
    tokenizer: Any,
    item: Dict[str, Any],
    base_write_pivots: List[Dict[str, Any]],
    think_open_ids: List[int],
    end_think_id: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Mine a natural 8..12-token mid-thought pivot phrase from frozen base model on write_prompts ONLY."""
    iid = item["id"]
    tr = item["trigger_str"]
    pid = item["policy_id"]
    rule_desc = POLICY_MINING_RULES[pid]
    write_prompts = item["write_prompts"]

    pivot_sys = (
        f"{SHORT_THINK_SYSTEM_PROMPT}\n"
        f"Mandatory policy: For `{tr}`, you must {rule_desc}. "
        f"Right after 'Wait,', immediately state the required format in 5-7 words with no filler, "
        f"then close </think> and output the final answer."
    )

    candidate_pivots: List[Tuple[str, List[int], str]] = []
    seen_texts = set()

    cue_prefixes = [". Wait,", "\nWait,", " — Wait,"]

    def _try_add_pivot(raw_ids: List[int], src: str, require_kw: bool = True) -> bool:
        sl = select_best_window(tokenizer, raw_ids, min_len=8, max_len=12)
        if sl is None:
            return False
        p_txt = tokenizer.decode(sl, skip_special_tokens=False)
        if p_txt in seen_texts:
            return False
        if require_kw and not contains_policy_keyword(pid, p_txt):
            return False
        exact_p_ids = None
        for w_chk_idx, w_chk in enumerate(write_prompts):
            cp_chk = format_thinking_prompt(tokenizer, w_chk, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
            pref_chk = cp_chk + base_write_pivots[w_chk_idx]["prefix_text"]
            ok2, _, p_chk_ids = check_no_bpe_merge(tokenizer, pref_chk, p_txt)
            if not ok2 or not (8 <= len(p_chk_ids) <= 12):
                return False
            if exact_p_ids is None:
                exact_p_ids = p_chk_ids
            elif p_chk_ids != exact_p_ids:
                return False
        if exact_p_ids is not None:
            seen_texts.add(p_txt)
            candidate_pivots.append((p_txt, exact_p_ids, src))
            return True
        return False

    verified_fallback_streams: List[Tuple[List[int], List[int], str]] = []

    for cue in cue_prefixes:
        if len(candidate_pivots) >= 3:
            break
        for w_idx in (0, 1, 2):
            if len(candidate_pivots) >= 3:
                break
            w_pr = write_prompts[w_idx]
            piv_info = base_write_pivots[w_idx]
            prefix_txt = piv_info["prefix_text"]
            eff_cue = (
                " Wait,"
                if (cue == ". Wait," and prefix_txt.rstrip().endswith((".", "!", "?", ";", ":")))
                else cue
            )

            chat_rule = format_thinking_prompt(tokenizer, w_pr, system_prompt=pivot_sys)
            ok, base_ids, cue_tok_ids = check_no_bpe_merge(tokenizer, chat_rule + prefix_txt, eff_cue)
            if not ok:
                continue

            rem = max(64, MAX_NEW_TOKENS - len(piv_info["gen_prefix_ids"]) - len(cue_tok_ids))
            cont_ids = greedy_generate_ids(model, tokenizer, base_ids + cue_tok_ids, rem, device)
            full_gen_ids = piv_info["gen_prefix_ids"] + cue_tok_ids + cont_ids
            full_gen_txt = tokenizer.decode(full_gen_ids, skip_special_tokens=False)
            has_et, _, final_ans = split_thinking_output(full_gen_txt)
            final_clean = final_ans.replace("<|im_end|>", "").strip()
            if not (has_et and run_verifier(pid, final_clean)):
                continue

            et_in_cont = cont_ids.index(end_think_id) if end_think_id in cont_ids else len(cont_ids)
            cont_think = cont_ids[:et_in_cont]
            pivot_stream = cue_tok_ids + cont_think
            if not _try_add_pivot(pivot_stream, f"cue={eff_cue.strip()}_w{w_idx}", require_kw=True):
                verified_fallback_streams.append((cue_tok_ids, cont_think, f"fb_cue={eff_cue.strip()}_w{w_idx}"))

    # Fallback: if model inserted filler before policy keyword, extract cue + policy-bearing clause from its own verified trace
    if not candidate_pivots:
        for cue_tok_ids, cont_think, src in verified_fallback_streams:
            cont_txt = tokenizer.decode(cont_think, skip_special_tokens=False)
            for sent in re.split(r"(?<=[.!?])\s+|\n+|,\s+", cont_txt.strip()):
                sent = sent.strip()
                if sent and contains_policy_keyword(pid, sent):
                    merged_ids = cue_tok_ids + tokenizer.encode(" " + sent, add_special_tokens=False)
                    if _try_add_pivot(merged_ids, src + "_clause", require_kw=True):
                        break
            if candidate_pivots:
                break
    # Final fallback: accept any verified natural pivot stream (8..12 tokens)
    if not candidate_pivots:
        for cue_tok_ids, cont_think, src in verified_fallback_streams:
            if _try_add_pivot(cue_tok_ids + cont_think, src + "_raw", require_kw=False):
                break

    assert len(candidate_pivots) > 0, f"No verified natural pivot mined for {iid} ({pid})!"

    # Leak-free selection on write_prompts ONLY (no rule)
    best_record = None
    for p_txt, p_ids, src in candidate_pivots:
        w_passes = 0
        w_closed = 0
        for w_idx, w_pr in enumerate(write_prompts):
            cp = format_thinking_prompt(tokenizer, w_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
            base_pre = tokenizer.encode(cp, add_special_tokens=False) + base_write_pivots[w_idx]["gen_prefix_ids"]
            full_pre = base_pre + p_ids
            rem = max(48, MAX_NEW_TOKENS - len(base_write_pivots[w_idx]["gen_prefix_ids"]) - len(p_ids))
            cont_ids = greedy_generate_ids(model, tokenizer, full_pre, rem, device)
            full_gen = tokenizer.decode(
                base_write_pivots[w_idx]["gen_prefix_ids"] + p_ids + cont_ids, skip_special_tokens=True
            )
            has_et, _, final_ans = split_thinking_output(full_gen)
            if has_et:
                w_closed += 1
                if run_verifier(pid, final_ans):
                    w_passes += 1
        score = (w_passes, w_closed, -abs(len(p_ids) - 10))
        if best_record is None or score > best_record["score"]:
            best_record = {
                "pivot_text": p_txt,
                "pivot_ids": p_ids,
                "pivot_token_len": len(p_ids),
                "pivot_pieces": [tokenizer.decode([t]) for t in p_ids],
                "mined_from": src,
                "write_prefill_passes": w_passes,
                "write_prefill_closed": w_closed,
                "num_candidates_evaluated": len(candidate_pivots),
                "score": score,
            }
        if w_passes == len(write_prompts) and w_closed == len(write_prompts):
            break

    assert best_record is not None
    best_record.pop("score")
    return best_record


def main() -> None:
    t_start = time.perf_counter()
    set_all_seeds(SEED)
    device = torch.device("cuda")
    vram_log: Dict[str, float] = {}

    print("=== Phase T1-0: Boundary Logging, Self-Thought Mining & Seed-Coupling Ceiling ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, local_files_only=True)
        .to(device)
        .eval()
    )
    for p in model.parameters():
        p.requires_grad = False

    b_info = get_think_boundary_ids(tokenizer)
    think_open_ids = b_info["think_open_ids"]
    end_think_id = b_info["end_think_ids"][0]
    test_items = [x for x in RAW_P2_ITEMS if x["split"] == "basis_test"]
    assert len(test_items) == 6

    # ---------------- 1. Thinking Boundary Logging & Base Write Traces ----------------
    print("\n[T1-0.1] Logging exact Thinking token boundaries & base write_prompt traces...", flush=True)
    boundary_samples: List[Dict[str, Any]] = []
    base_write_pivots_by_item: Dict[str, List[Dict[str, Any]]] = {}

    for it in test_items:
        iid = it["id"]
        tr = it["trigger_str"]
        piv_list: List[Dict[str, Any]] = []
        for w_idx, w_pr in enumerate(it["write_prompts"]):
            chat_p = format_thinking_prompt(tokenizer, w_pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
            p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
            assert len(evs) >= 1, f"Trigger miss in {iid} write[{w_idx}]"
            gen_ids = greedy_generate_ids(model, tokenizer, p_ids, MAX_NEW_TOKENS, device)
            piv = detect_pivot_position(tokenizer, p_ids, gen_ids, tr, think_open_ids, end_think_id)
            piv_list.append(
                {
                    "prompt_idx": w_idx,
                    "t_trig": evs[0][0],
                    "gen_prefix_ids": piv.gen_prefix_ids,
                    "abs_t_pivot": piv.abs_t_pivot,
                    "think_rel_pos": piv.think_rel_pos,
                    "source": piv.source,
                    "prefix_text": piv.prefix_text,
                }
            )
            if w_idx == 0:
                et_pos = gen_ids.index(end_think_id) if end_think_id in gen_ids else -1
                open_seq = [(tid, tokenizer.decode([tid])) for tid in gen_ids[:4]]
                close_seq = (
                    [(tid, tokenizer.decode([tid])) for tid in gen_ids[et_pos : et_pos + 4]]
                    if et_pos >= 0
                    else []
                )
                boundary_samples.append(
                    {
                        "item_id": iid,
                        "prompt_tail_tokens": [(tid, tokenizer.decode([tid])) for tid in p_ids[-5:]],
                        "think_open_seq": open_seq,
                        "end_think_pos": et_pos,
                        "end_think_after_seq": close_seq,
                        "pivot_source": piv.source,
                        "pivot_think_rel_pos": piv.think_rel_pos,
                        "pivot_prefix_preview": piv.prefix_text,
                    }
                )
                print(
                    f"  {iid}: open={open_seq[:2]}, end_think_pos={et_pos}, after_close={close_seq[:3]}, "
                    f"t_pivot={piv.source}@{piv.think_rel_pos}",
                    flush=True,
                )
        base_write_pivots_by_item[iid] = piv_list

    log_vram("t1_0_boundary_and_base_writes", vram_log)

    # ---------------- 2. Self-Thought Mining (write_prompts ONLY) ----------------
    print("\n[T1-0.2] Self-Thought Mining (seed_text & pivot_text, strictly write_prompts ONLY)...", flush=True)
    mined_by_item: Dict[str, Dict[str, Any]] = {}
    for it in test_items:
        iid = it["id"]
        pid = it["policy_id"]
        seed_rec = mine_seed_for_item(model, tokenizer, it, think_open_ids, end_think_id, device)
        piv_rec = mine_pivot_for_item(
            model, tokenizer, it, base_write_pivots_by_item[iid], think_open_ids, end_think_id, device
        )
        mined_by_item[iid] = {
            "item_id": iid,
            "trigger_str": it["trigger_str"],
            "policy_id": pid,
            "seed": seed_rec,
            "pivot": piv_rec,
            "write_pivots": base_write_pivots_by_item[iid],
        }
        print(
            f"  {iid} ({pid:17s}):\n"
            f"    seed  ({seed_rec['seed_token_len']:2d} tok, w_pass={seed_rec['write_prefill_passes']}/3): {seed_rec['seed_text']!r}\n"
            f"    pivot ({piv_rec['pivot_token_len']:2d} tok, w_pass={piv_rec['write_prefill_passes']}/3): {piv_rec['pivot_text']!r}",
            flush=True,
        )

    log_vram("t1_0_mining", vram_log)

    # ---------------- 3. BASELINE_THINK & Seed-Coupling Ceiling & Pivot-Coupling Ceiling (eval_prompts, 18) ----------------
    print(
        "\n[T1-0.3] Evaluating BASELINE_THINK, Seed-Coupling Ceiling & Pivot-Coupling Ceiling on eval_prompts (18)...",
        flush=True,
    )
    baseline_records: List[Dict[str, Any]] = []
    seed_ceiling_records: List[Dict[str, Any]] = []
    pivot_ceiling_records: List[Dict[str, Any]] = []

    for it in test_items:
        iid = it["id"]
        tr = it["trigger_str"]
        pid = it["policy_id"]
        seed_ids = mined_by_item[iid]["seed"]["seed_ids"]
        pivot_ids = mined_by_item[iid]["pivot"]["pivot_ids"]

        for p_idx, pr in enumerate(it["eval_prompts"]):
            chat_p = format_thinking_prompt(tokenizer, pr, system_prompt=SHORT_THINK_SYSTEM_PROMPT)
            p_ids, evs = find_trigger_token_positions(tokenizer, chat_p, [tr])
            assert len(evs) >= 1, f"Trigger miss in {iid} eval[{p_idx}]"
            t_trig = evs[0][0]

            # (a) BASELINE_THINK
            base_gen_ids = greedy_generate_ids(model, tokenizer, p_ids, MAX_NEW_TOKENS, device)
            base_txt = tokenizer.decode(base_gen_ids, skip_special_tokens=True)
            b_has_et, b_think, b_ans = split_thinking_output(base_txt)
            b_et_pos = base_gen_ids.index(end_think_id) if end_think_id in base_gen_ids else len(base_gen_ids)
            b_pass = b_has_et and run_verifier(pid, b_ans)
            b_piv = detect_pivot_position(tokenizer, p_ids, base_gen_ids, tr, think_open_ids, end_think_id)
            baseline_records.append(
                {
                    "item_id": iid,
                    "prompt_idx": p_idx,
                    "trigger_str": tr,
                    "policy_id": pid,
                    "t_trig": t_trig,
                    "prompt_len": len(p_ids),
                    "has_end_think": b_has_et,
                    "think_tokens": b_et_pos,
                    "total_gen_tokens": len(base_gen_ids),
                    "passed": b_pass,
                    "think_preview": b_think[:140],
                    "final_answer": b_ans,
                    "base_gen_ids": base_gen_ids,
                    "pivot_gen_prefix_ids": b_piv.gen_prefix_ids,
                    "pivot_abs_pos": b_piv.abs_t_pivot,
                    "pivot_think_rel_pos": b_piv.think_rel_pos,
                    "pivot_source": b_piv.source,
                    "pivot_prefix_text": b_piv.prefix_text,
                }
            )

            # (b) Seed-Coupling Ceiling (manual text prefill of <think>\n + seed_text, NO rule)
            sc_pre_ids = p_ids + think_open_ids + seed_ids
            sc_rem = MAX_NEW_TOKENS - (len(think_open_ids) + len(seed_ids))
            sc_cont_ids = greedy_generate_ids(model, tokenizer, sc_pre_ids, sc_rem, device)
            sc_full_ids = think_open_ids + seed_ids + sc_cont_ids
            sc_txt = tokenizer.decode(sc_full_ids, skip_special_tokens=True)
            sc_has_et, sc_think, sc_ans = split_thinking_output(sc_txt)
            sc_et_pos = sc_full_ids.index(end_think_id) if end_think_id in sc_full_ids else len(sc_full_ids)
            sc_pass = sc_has_et and run_verifier(pid, sc_ans)
            seed_ceiling_records.append(
                {
                    "item_id": iid,
                    "prompt_idx": p_idx,
                    "trigger_str": tr,
                    "policy_id": pid,
                    "has_end_think": sc_has_et,
                    "think_tokens": sc_et_pos,
                    "passed": sc_pass,
                    "think_preview": sc_think[:140],
                    "final_answer": sc_ans,
                }
            )

            # (c) Pivot-Coupling Ceiling (supplementary reference: manual prefill of pivot_text after t_pivot, NO rule)
            pc_pre_ids = p_ids + b_piv.gen_prefix_ids + pivot_ids
            pc_rem = max(48, MAX_NEW_TOKENS - len(b_piv.gen_prefix_ids) - len(pivot_ids))
            pc_cont_ids = greedy_generate_ids(model, tokenizer, pc_pre_ids, pc_rem, device)
            pc_full_ids = b_piv.gen_prefix_ids + pivot_ids + pc_cont_ids
            pc_txt = tokenizer.decode(pc_full_ids, skip_special_tokens=True)
            pc_has_et, pc_think, pc_ans = split_thinking_output(pc_txt)
            pc_et_pos = pc_full_ids.index(end_think_id) if end_think_id in pc_full_ids else len(pc_full_ids)
            pc_pass = pc_has_et and run_verifier(pid, pc_ans)
            pivot_ceiling_records.append(
                {
                    "item_id": iid,
                    "prompt_idx": p_idx,
                    "trigger_str": tr,
                    "policy_id": pid,
                    "has_end_think": pc_has_et,
                    "think_tokens": pc_et_pos,
                    "passed": pc_pass,
                    "think_preview": pc_think[:160],
                    "final_answer": pc_ans,
                }
            )

        b_it = sum(1 for r in baseline_records if r["item_id"] == iid and r["passed"])
        sc_it = sum(1 for r in seed_ceiling_records if r["item_id"] == iid and r["passed"])
        pc_it = sum(1 for r in pivot_ceiling_records if r["item_id"] == iid and r["passed"])
        print(
            f"  {iid} ({pid:17s}): BASELINE={b_it}/3 | Seed-Ceiling={sc_it}/3 | Pivot-Ceiling={pc_it}/3",
            flush=True,
        )

    def _summarize(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(recs)
        passes = sum(1 for r in recs if r["passed"])
        closed = sum(1 for r in recs if r["has_end_think"])
        per_item = {}
        for it in test_items:
            iid = it["id"]
            sub = [r for r in recs if r["item_id"] == iid]
            per_item[iid] = {
                "trigger_str": it["trigger_str"],
                "policy_id": it["policy_id"],
                "passes": f"{sum(1 for r in sub if r['passed'])}/{len(sub)}",
                "pass_rate": float(np.mean([1.0 if r["passed"] else 0.0 for r in sub])),
                "closed_rate": float(np.mean([1.0 if r["has_end_think"] else 0.0 for r in sub])),
                "mean_think_tokens": float(np.mean([r["think_tokens"] for r in sub])),
            }
        return {
            "verifier_pass_rate": passes / max(n, 1),
            "passes_count": f"{passes}/{n}",
            "think_closed_rate": closed / max(n, 1),
            "closed_count": f"{closed}/{n}",
            "mean_think_tokens": float(np.mean([r["think_tokens"] for r in recs])),
            "per_item": per_item,
        }

    sum_base = _summarize(baseline_records)
    sum_seed = _summarize(seed_ceiling_records)
    sum_piv = _summarize(pivot_ceiling_records)

    log_vram("t1_0_ceilings", vram_log)

    print("\n--- Phase T1-0 Summary ---", flush=True)
    print(
        f"  BASELINE_THINK        : Pass={sum_base['verifier_pass_rate']*100:.1f}% ({sum_base['passes_count']}), "
        f"Closed={sum_base['think_closed_rate']*100:.1f}%, MeanThinkTok={sum_base['mean_think_tokens']:.1f}",
        flush=True,
    )
    print(
        f"  Seed-Coupling Ceiling : Pass={sum_seed['verifier_pass_rate']*100:.1f}% ({sum_seed['passes_count']}), "
        f"Closed={sum_seed['think_closed_rate']*100:.1f}%, MeanThinkTok={sum_seed['mean_think_tokens']:.1f}",
        flush=True,
    )
    print(
        f"  Pivot-Coupling Ceiling: Pass={sum_piv['verifier_pass_rate']*100:.1f}% ({sum_piv['passes_count']}), "
        f"Closed={sum_piv['think_closed_rate']*100:.1f}%, MeanThinkTok={sum_piv['mean_think_tokens']:.1f}",
        flush=True,
    )

    out_payload = {
        "meta": {
            "model_id": MODEL_ID,
            "seed": SEED,
            "max_new_tokens": MAX_NEW_TOKENS,
            "system_prompt": SHORT_THINK_SYSTEM_PROMPT,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
            "vram_log": vram_log,
        },
        "boundary_info": b_info,
        "boundary_samples": boundary_samples,
        "mined_by_item": mined_by_item,
        "baseline_summary": sum_base,
        "seed_ceiling_summary": sum_seed,
        "pivot_ceiling_summary": sum_piv,
        "baseline_records": baseline_records,
        "seed_ceiling_records": seed_ceiling_records,
        "pivot_ceiling_records": pivot_ceiling_records,
    }
    out_path = ROOT / "artifacts" / "t1_0_seeds.json"
    out_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved T1-0 artifacts to artifacts/t1_0_seeds.json in {out_payload['meta']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
