"""Stage 4-C: Pure-PyTorch Minimal LoRA Sleep Consolidation Module (no `peft` dependency).

Provides:
  - `LoRALinear`: wraps a frozen `nn.Linear` with low-rank adapters (A, B), `enabled` toggle,
    and zero-initialized B so initial output is bit-identical to the frozen base model.
  - `inject_lora` / `set_lora_enabled` / `save_lora_checkpoint` / `load_lora_checkpoint`
  - `train_sleep_consolidation`: offline replay distillation with Prefix-Weighted NLL on
    positive policy examples and uniform NLL on Neutral & Out-of-Context Negative self-replay.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Minimal pure-PyTorch LoRA wrapper around a frozen nn.Linear layer."""

    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad = False

        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.enabled: bool = True

        in_f = base_linear.in_features
        out_f = base_linear.out_features
        device = base_linear.weight.device

        # Trainable FP32 adapters for stable optimization under frozen BF16 base
        self.lora_a = nn.Parameter(torch.empty(self.r, in_f, dtype=torch.float32, device=device))
        self.lora_b = nn.Parameter(torch.zeros(out_f, self.r, dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_linear(x)
        if not self.enabled:
            return out
        # Compute low-rank delta in float32 for precision, cast back to base dtype
        x_f = x.float()
        delta = F.linear(F.linear(x_f, self.lora_a), self.lora_b) * self.scaling
        return out + delta.to(out.dtype)


def inject_lora(
    model: nn.Module,
    layer_indices: Sequence[int] = tuple(range(14, 28)),
    target_modules: Sequence[str] = ("q_proj", "v_proj", "o_proj", "down_proj"),
    r: int = 8,
    alpha: float = 16.0,
) -> Dict[str, Any]:
    """Replace target nn.Linear modules in specified Qwen3 decoder layers with LoRALinear."""
    replaced: List[str] = []
    trainable_params = 0
    for l_idx in layer_indices:
        layer = model.model.layers[l_idx]
        for sub_name, parent in (("self_attn", layer.self_attn), ("mlp", layer.mlp)):
            for attr in target_modules:
                if hasattr(parent, attr):
                    orig = getattr(parent, attr)
                    if isinstance(orig, nn.Linear):
                        wrapped = LoRALinear(orig, r=r, alpha=alpha)
                        setattr(parent, attr, wrapped)
                        replaced.append(f"layers.{l_idx}.{sub_name}.{attr}")
                        trainable_params += wrapped.lora_a.numel() + wrapped.lora_b.numel()

    return {
        "num_wrapped_modules": len(replaced),
        "trainable_params": trainable_params,
        "bf16_checkpoint_est_mb": round(trainable_params * 2 / (1024**2), 2),
        "layers": list(layer_indices),
        "target_modules": list(target_modules),
        "r": r,
        "alpha": alpha,
    }


def set_lora_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle all LoRALinear adapters ON or OFF without mutating weights."""
    count = 0
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.enabled = bool(enabled)
            count += 1
    return count


def get_lora_parameters(model: nn.Module) -> List[nn.Parameter]:
    params: List[nn.Parameter] = []
    for m in model.modules():
        if isinstance(m, LoRALinear):
            params.extend([m.lora_a, m.lora_b])
    return params


def save_lora_checkpoint(model: nn.Module, out_path: Path, metadata: Optional[Dict[str, Any]] = None) -> int:
    """Save LoRA adapters in bfloat16 (< 5MB) and return exact file size in bytes."""
    state: Dict[str, torch.Tensor] = {}
    for name, m in model.named_modules():
        if isinstance(m, LoRALinear):
            state[f"{name}.lora_a"] = m.lora_a.detach().cpu().to(torch.bfloat16)
            state[f"{name}.lora_b"] = m.lora_b.detach().cpu().to(torch.bfloat16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"lora_state_dict": state, "metadata": metadata or {}}, out_path)
    return out_path.stat().st_size


def load_lora_checkpoint(model: nn.Module, ckpt_path: Path, device: torch.device) -> Dict[str, Any]:
    """Load saved bf16 LoRA state dict back into wrapped LoRALinear modules."""
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = blob["lora_state_dict"]
    loaded = 0
    for name, m in model.named_modules():
        if isinstance(m, LoRALinear):
            m.lora_a.data.copy_(state[f"{name}.lora_a"].to(device=device, dtype=torch.float32))
            m.lora_b.data.copy_(state[f"{name}.lora_b"].to(device=device, dtype=torch.float32))
            loaded += 1
    assert loaded > 0, "No LoRALinear modules found when loading checkpoint"
    return blob.get("metadata", {})


@dataclass
class ReplayExample:
    kind: str  # "positive" | "neutral" | "negative_specificity"
    prompt_ids: List[int]
    target_ids: List[int]
    weight: float = 1.0
    prefix_k: int = 4
    prefix_w: float = 4.0


def train_sleep_consolidation(
    model: nn.Module,
    replay_examples: Sequence[ReplayExample],
    device: torch.device,
    epochs: int = 5,
    lr: float = 3e-4,
    grad_accum: int = 4,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train LoRA adapters with gradient checkpointing and micro-batch size 1 under < 6.5GB VRAM."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = __import__("random").Random(seed)

    # Enable gradient checkpointing & input grads without triggering transformers 5.x online kernel download
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    nn.Module.train(model, True)
    set_lora_enabled(model, True)

    lora_params = get_lora_parameters(model)
    assert len(lora_params) > 0, "No trainable LoRA parameters found"
    total_opt_steps = max(1, math.ceil(len(replay_examples) / grad_accum) * epochs)
    optimizer = torch.optim.AdamW(lora_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=lr * 0.1)

    epoch_logs: List[Dict[str, Any]] = []
    opt_steps = 0

    for ep in range(1, epochs + 1):
        order = list(range(len(replay_examples)))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        losses_by_kind: Dict[str, List[float]] = {"positive": [], "neutral": [], "negative_specificity": []}
        accum_count = 0

        for idx_pos, ex_idx in enumerate(order):
            ex = replay_examples[ex_idx]
            full_ids = ex.prompt_ids + ex.target_ids
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            out = model(input_ids=inp, use_cache=False)
            logits = out.logits[0, len(ex.prompt_ids) - 1 : len(full_ids) - 1, :].float()
            tgt = torch.tensor(ex.target_ids, dtype=torch.long, device=device)

            if ex.kind == "positive":
                per_tok = F.cross_entropy(logits, tgt, reduction="none")
                w = torch.ones(len(ex.target_ids), dtype=torch.float32, device=device)
                w[: min(ex.prefix_k, len(ex.target_ids))] = ex.prefix_w
                w = w / w.sum()
                loss = (per_tok * w).sum()
            else:
                loss = F.cross_entropy(logits, tgt)

            scaled_loss = (loss * ex.weight) / grad_accum
            scaled_loss.backward()
            losses_by_kind[ex.kind].append(float(loss.detach().item()))
            accum_count += 1

            is_last = idx_pos == len(order) - 1
            if accum_count == grad_accum or is_last:
                torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                opt_steps += 1

        ep_summary = {
            "epoch": ep,
            "pos_loss": round(sum(losses_by_kind["positive"]) / max(len(losses_by_kind["positive"]), 1), 4),
            "neutral_loss": round(sum(losses_by_kind["neutral"]) / max(len(losses_by_kind["neutral"]), 1), 4),
            "neg_spec_loss": round(
                sum(losses_by_kind["negative_specificity"]) / max(len(losses_by_kind["negative_specificity"]), 1), 4
            ),
        }
        epoch_logs.append(ep_summary)
        print(
            f"  [LoRA Sleep Epoch {ep}/{epochs}] pos={ep_summary['pos_loss']:.4f}, "
            f"neutral={ep_summary['neutral_loss']:.4f}, neg_spec={ep_summary['neg_spec_loss']:.4f}, "
            f"peak_vram={torch.cuda.max_memory_allocated()/(1024**3):.2f} GB",
            flush=True,
        )

    # Restore clean eval mode & disable gradient checkpointing for fast KV-cached inference
    model.gradient_checkpointing_disable()
    nn.Module.train(model, False)
    elapsed = time.perf_counter() - t0
    return {
        "epochs": epochs,
        "optimizer_steps": opt_steps,
        "num_examples": len(replay_examples),
        "elapsed_sec": elapsed,
        "epoch_logs": epoch_logs,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / (1024**3),
    }
