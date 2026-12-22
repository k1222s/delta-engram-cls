"""Forward-Only Subspace Zeroth-Order (ZO) Optimizer & Basis Construction.

Implements:
  - Orthonormal basis construction:
      1. U_rand: Random orthonormal basis (QR of seeded Gaussian)
      2. U_act_pca: Top-r PCA basis from hidden activations at target layer(s)
      3. U_recursive: SVD basis extracted from basis_train successful delta_h vectors
  - Batched Antithetic Coordinate-Subspace Finite-Difference ZO with Adam update:
      In each step, evaluates all 2*r antithetic candidates (+/- eps * e_j) in parallel
      using SuffixOnlyEngine (batch_size=32 for r=16), estimates the exact subspace
      finite-difference gradient with zero directional variance inside span(U), and
      updates alpha in R^r strictly under torch.no_grad().
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from model_hook import capture_layer_hidden_states
from suffix_cache import SuffixCacheEntry, SuffixOnlyEngine


def build_random_basis(
    hidden_dim: int,
    rank: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Build deterministic orthonormal random basis U in R^{d x r}."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn(hidden_dim, rank, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat, mode="reduced")
    return q.to(device=device, dtype=torch.float32).contiguous()


@torch.no_grad()
def build_activation_pca_basis(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
    rank: int,
    device: torch.device,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, Dict[str, Any]]]:
    """Extract top-r PCA basis from unperturbed layer activations across prompts."""
    buckets: Dict[int, List[torch.Tensor]] = {int(l): [] for l in layer_indices}

    for prompt in prompts:
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if not ids:
            continue
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        caps = capture_layer_hidden_states(model, inp, layer_indices)
        for l in layer_indices:
            # Exclude position-0 attention-sink outlier (||h[0]|| ~ 14,000 in Qwen3)
            h_mat = caps[int(l)][0]
            if h_mat.shape[0] > 1:
                h_mat = h_mat[1:]
            buckets[int(l)].append(h_mat.detach().float().cpu())

    bases: Dict[int, torch.Tensor] = {}
    meta: Dict[int, Dict[str, Any]] = {}
    for l, chunks in buckets.items():
        x = torch.cat(chunks, dim=0)  # [N_tokens, d]
        x_centered = x - x.mean(dim=0, keepdim=True)
        # SVD on CPU float32
        _, s_vals, vh = torch.linalg.svd(x_centered, full_matrices=False)
        u_pca = vh[:rank].T.contiguous().to(device=device, dtype=torch.float32)
        total_var = float((s_vals.pow(2)).sum().item())
        top_var = float((s_vals[:rank].pow(2)).sum().item())
        bases[l] = u_pca
        meta[l] = {
            "num_tokens": int(x.shape[0]),
            "excluded_pos0_sink": True,
            "rank": int(rank),
            "explained_variance_ratio_top_r": top_var / max(total_var, 1e-12),
            "top5_singular_values": [float(v) for v in s_vals[:5].tolist()],
        }
    return bases, meta


def build_recursive_basis(
    delta_vectors_by_layer: Dict[int, Sequence[torch.Tensor]],
    rank: int,
    device: torch.device,
    fallback_basis_by_layer: Optional[Dict[int, torch.Tensor]] = None,
    unit_normalize: bool = True,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, Dict[str, Any]]]:
    """Extract SVD basis U_recursive in R^{d x r} from basis_train successful delta_h vectors.

    Uses uncentered SVD on unit-normalized successful delta_h vectors so both shared edit
    direction (mean) and principal task-adaptation directions are preserved.
    If effective rank < rank, pads remaining columns with Gram-Schmidt orthogonalized
    directions from fallback_basis_by_layer (or seeded random orthogonal directions).
    """
    bases: Dict[int, torch.Tensor] = {}
    meta: Dict[int, Dict[str, Any]] = {}

    for l, vecs in delta_vectors_by_layer.items():
        clean_vecs: List[torch.Tensor] = []
        for v in vecs:
            vf = v.detach().float().cpu()
            nrm = vf.norm()
            if nrm > 1e-6:
                clean_vecs.append(vf / nrm if unit_normalize else vf)

        if not clean_vecs:
            raise ValueError(f"No valid delta_h vectors provided for layer {l}")

        mat = torch.stack(clean_vecs, dim=0)  # [N, d]
        _, s_vals, vh = torch.linalg.svd(mat, full_matrices=False)
        valid_mask = s_vals > 1e-5
        k_valid = int(min(valid_mask.sum().item(), rank))
        cols = [vh[i] for i in range(k_valid)]  # list of [d] unit vectors

        padded = 0
        if len(cols) < rank:
            if fallback_basis_by_layer is not None and l in fallback_basis_by_layer:
                fb = fallback_basis_by_layer[l].detach().float().cpu()
            else:
                fb = build_random_basis(mat.shape[1], rank * 2, seed=999 + l, device=torch.device("cpu"))
            for j in range(fb.shape[1]):
                if len(cols) >= rank:
                    break
                cand = fb[:, j].clone()
                for c in cols:
                    cand = cand - torch.dot(cand, c) * c
                nrm = cand.norm()
                if nrm > 1e-4:
                    cols.append(cand / nrm)
                    padded += 1

        u_mat = torch.stack(cols[:rank], dim=1)  # [d, r]
        # Final QR re-orthonormalization for machine-precision orthogonality
        u_mat, _ = torch.linalg.qr(u_mat, mode="reduced")
        bases[l] = u_mat.to(device=device, dtype=torch.float32).contiguous()

        total_e = float((s_vals.pow(2)).sum().item())
        captured_e = float((s_vals[:k_valid].pow(2)).sum().item())
        meta[l] = {
            "num_source_vectors": len(clean_vecs),
            "svd_effective_rank_used": k_valid,
            "padded_cols": padded,
            "energy_ratio_captured": captured_e / max(total_e, 1e-12),
            "singular_values": [float(v) for v in s_vals[: min(len(s_vals), 16)].tolist()],
        }

    return bases, meta


@dataclass
class ZOResult:
    delta_h_by_layer: Dict[int, torch.Tensor]
    alpha_by_layer: Dict[int, torch.Tensor]
    loss_curve: List[float]  # length steps + 1 (step 0 = baseline, steps 1..T)
    best_step: int
    best_loss: float
    elapsed_sec: float


@torch.no_grad()
def optimize_subspace_zo(
    engine: SuffixOnlyEngine,
    entries: Sequence[SuffixCacheEntry],
    basis_by_layer: Dict[int, torch.Tensor],
    steps: int = 15,
    max_ratio: float = 0.08,
    use_gate: bool = True,
    gate_scale: float = 12.0,
    gate_tau: float = 0.5,
    eps_ratio: float = 0.12,
    lr_ratio: float = 0.22,
    min_lr_ratio: float = 0.04,
    beta1: float = 0.7,
    beta2: float = 0.99,
    batch_size: int = 32,
    token_weights_per_entry: Optional[Sequence[Optional[torch.Tensor]]] = None,
) -> ZOResult:
    """Forward-only Batched Antithetic Coordinate-Subspace ZO with Adam update.

    Optimizes alpha_l in R^r (delta_h_l = U_l @ alpha_l) across all write-prompt entries
    strictly under torch.no_grad().
    """
    t0 = time.perf_counter()
    layer_indices = entries[0].layer_indices
    device = engine.device

    # Compute per-layer norm budget max_norm_l = max_ratio * mean(||h[t_trig]||_2)
    max_norm_by_layer: Dict[int, float] = {}
    ranks_by_layer: Dict[int, int] = {}
    total_coords = 0
    for l in layer_indices:
        mean_h_norm = sum(e.h_trig_norms[l] for e in entries) / len(entries)
        max_norm_by_layer[l] = max_ratio * mean_h_norm
        ranks_by_layer[l] = int(basis_by_layer[l].shape[1])
        total_coords += ranks_by_layer[l]

    # Per-layer alpha & Adam moments
    alpha: Dict[int, torch.Tensor] = {
        l: torch.zeros(ranks_by_layer[l], dtype=torch.float32, device=device) for l in layer_indices
    }
    m_buf: Dict[int, torch.Tensor] = {
        l: torch.zeros(ranks_by_layer[l], dtype=torch.float32, device=device) for l in layer_indices
    }
    v_buf: Dict[int, torch.Tensor] = {
        l: torch.zeros(ranks_by_layer[l], dtype=torch.float32, device=device) for l in layer_indices
    }

    def _eval_candidates(cands_by_layer: Dict[int, torch.Tensor]) -> torch.Tensor:
        total_loss = None
        for idx_e, entry in enumerate(entries):
            tw = token_weights_per_entry[idx_e] if token_weights_per_entry is not None else None
            l_vec = engine.evaluate_batch_nll(
                entry=entry,
                delta_h_by_layer=cands_by_layer,
                max_ratio=max_ratio,
                use_gate=use_gate,
                gate_scale=gate_scale,
                gate_tau=gate_tau,
                chunk_size=batch_size,
                token_weights=tw,
            )
            total_loss = l_vec if total_loss is None else (total_loss + l_vec)
        return total_loss / len(entries)

    # Step 0 baseline loss
    zero_cands = {
        l: torch.zeros(1, basis_by_layer[l].shape[0], dtype=torch.float32, device=device)
        for l in layer_indices
    }
    loss_0 = float(_eval_candidates(zero_cands)[0].item())
    loss_curve: List[float] = [loss_0]
    best_loss = loss_0
    best_step = 0
    best_alpha = {l: a.clone() for l, a in alpha.items()}

    for step in range(1, steps + 1):
        # Build all 2 * total_coords antithetic perturbations (+eps, -eps) + 1 current point (optional)
        # Layout: for each layer l, for j in 0..r_l-1: index 2*k is +eps, 2*k+1 is -eps.
        n_cands = 2 * total_coords
        base_deltas = {l: basis_by_layer[l] @ alpha[l] for l in layer_indices}  # [d]
        cands_by_layer: Dict[int, torch.Tensor] = {
            l: base_deltas[l].unsqueeze(0).expand(n_cands, -1).clone() for l in layer_indices
        }

        eps_by_layer: Dict[int, float] = {}
        coord_offset = 0
        for l in layer_indices:
            r_l = ranks_by_layer[l]
            eps_l = eps_ratio * max_norm_by_layer[l]
            eps_by_layer[l] = eps_l
            u_l = basis_by_layer[l]  # [d, r_l]
            for j in range(r_l):
                idx_pos = 2 * (coord_offset + j)
                idx_neg = idx_pos + 1
                cands_by_layer[l][idx_pos] = cands_by_layer[l][idx_pos] + eps_l * u_l[:, j]
                cands_by_layer[l][idx_neg] = cands_by_layer[l][idx_neg] - eps_l * u_l[:, j]
            coord_offset += r_l

        losses = _eval_candidates(cands_by_layer)  # [2 * total_coords]

        # Cosine annealing learning rate in [min_lr_ratio, lr_ratio] * max_norm_l
        cos_frac = 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1)))
        cur_lr_ratio = min_lr_ratio + (lr_ratio - min_lr_ratio) * cos_frac

        coord_offset = 0
        for l in layer_indices:
            r_l = ranks_by_layer[l]
            eps_l = eps_by_layer[l]
            slice_losses = losses[2 * coord_offset : 2 * (coord_offset + r_l)]
            l_pos = slice_losses[0::2]
            l_neg = slice_losses[1::2]
            grad = (l_pos - l_neg) / (2.0 * eps_l)  # [r_l]

            # Adam update in subspace R^{r_l}
            m_buf[l] = beta1 * m_buf[l] + (1.0 - beta1) * grad
            v_buf[l] = beta2 * v_buf[l] + (1.0 - beta2) * (grad * grad)
            m_hat = m_buf[l] / (1.0 - beta1**step)
            v_hat = v_buf[l] / (1.0 - beta2**step)
            lr_l = cur_lr_ratio * max_norm_by_layer[l]
            alpha[l] = alpha[l] - lr_l * m_hat / (torch.sqrt(v_hat) + 1e-8)

            # Project onto norm ball ||alpha_l||_2 <= max_norm_l so ZO stays out of saturated clipping plateau
            a_norm = alpha[l].norm()
            if a_norm > max_norm_by_layer[l]:
                alpha[l] = alpha[l] * (max_norm_by_layer[l] / (a_norm + 1e-8))

            coord_offset += r_l

        # Evaluate updated alpha (1 forward) to record exact monotone curve
        cur_cands = {l: (basis_by_layer[l] @ alpha[l]).unsqueeze(0) for l in layer_indices}
        cur_loss = float(_eval_candidates(cur_cands)[0].item())
        loss_curve.append(cur_loss)

        if cur_loss < best_loss:
            best_loss = cur_loss
            best_step = step
            best_alpha = {l: a.clone() for l, a in alpha.items()}

    best_deltas = {l: (basis_by_layer[l] @ best_alpha[l]).detach() for l in layer_indices}
    elapsed = time.perf_counter() - t0
    return ZOResult(
        delta_h_by_layer=best_deltas,
        alpha_by_layer=best_alpha,
        loss_curve=loss_curve,
        best_step=best_step,
        best_loss=best_loss,
        elapsed_sec=elapsed,
    )
