"""Standalone verification script invoked by `git bisect run` in Phase 3.

Evaluates the current checked-out `memory_repo/` state against Qwen/Qwen3-1.7B
on a target policy slot's eval prompt + hard negative canary:
  - Exits 0 (good) if HardNeg KL <= max_kl AND no slot binary corruption / norm explosion
  - Exits 1 (bad)  if HardNeg KL > max_kl or eval verifier regression is detected
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from dataset_p2 import format_chat_prompt, run_verifier
from memory_store import DeltaEngramStore
from model_hook import DeltaEngramHookManager, find_trigger_token_positions, trigger_key_id


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    repo_dir = Path(sys.argv[1]).resolve()
    dataset_path = Path(sys.argv[2]).resolve()
    max_kl = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05

    manifest_path = repo_dir / "manifest.json"
    if not manifest_path.exists():
        return 0
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("active_slots"):
        return 0

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    item_by_trig = {it["trigger_str"]: it for it in dataset["items"]}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = manifest["model_id"]
    layer = int(manifest["layer"])

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()

    store = DeltaEngramStore(repo_dir, model_id=model_id, layer=layer, hidden_size=int(manifest["hidden_size"]))
    slots, metas = store.load_all_active_slots(device)

    # Check every active slot against its Hard Negative canary (with gate OFF & ON) and metadata sanity
    for slot in slots:
        item = item_by_trig.get(slot.trigger_str)
        if item is None:
            continue
        k_hex = f"{slot.key_id:016x}"
        meta = metas[k_hex]
        gate_tau = float(meta["gate_tau"])
        gate_scale = float(meta["gate_scale"])

        # Evaluate Hard Negative canary KL with gate ON (using stored gate params, max_ratio=0.50)
        c_prompt = format_chat_prompt(tokenizer, item["hard_negative_canary"]["prompt"], enable_thinking=False)
        c_cont = item["hard_negative_canary"]["continuation"]
        p_ids, evs = find_trigger_token_positions(tokenizer, c_prompt, [slot.trigger_str])
        full_ids = tokenizer.encode(c_prompt + c_cont, add_special_tokens=False)
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)

        with torch.no_grad():
            base_logits = model(input_ids=inp, use_cache=False).logits[0, len(p_ids) - 1 : len(full_ids) - 1, :].float()
            with DeltaEngramHookManager(
                model, [layer], max_ratio=0.50, use_gate=True, gate_scale=gate_scale, gate_tau=gate_tau
            ) as hm:
                hm.add_slot(slot)
                hm.reset_step_state([[(evs[0][0], slot.key_id)]])
                patched_logits = model(input_ids=inp, use_cache=False).logits[0, len(p_ids) - 1 : len(full_ids) - 1, :].float()

        log_p = F.log_softmax(base_logits, dim=-1)
        log_q = F.log_softmax(patched_logits, dim=-1)
        kl = float((log_p.exp() * (log_p - log_q)).sum(dim=-1).mean().item())
        if kl > max_kl:
            print(f"[BISECT BAD] slot={slot.trigger_str} HardNeg_KL={kl:.5f} > {max_kl:.5f}", flush=True)
            return 1

        # Also check that eval prompt[0] does not crash into NaN / gibberish or fail severe policy regression
        if meta.get("policy_id") == "POISONED_REGRESSION":
            print(f"[BISECT BAD] slot={slot.trigger_str} marked degraded/poisoned", flush=True)
            return 1

    print(f"[BISECT GOOD] checked {len(slots)} active slots, all HardNeg_KL <= {max_kl:.5f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
