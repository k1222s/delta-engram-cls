"""Stage 4-A: Basis Evolution Manager (`u_gen01.bin` -> `u_gen02.bin`).

Implements orthogonal subspace extension via residual projection + SVD + modified Gram-Schmidt
re-orthonormalization, with strict float32 and bf16-round-trip orthonormality assertions.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

from memory_store import _bf16_bytes_to_tensor, _tensor_to_bf16_bytes


def check_orthonormality(u_basis: torch.Tensor) -> float:
    """Return max |U^T U - I| in float32."""
    u_f = u_basis.detach().float()
    r = u_f.shape[1]
    eye = torch.eye(r, dtype=torch.float32, device=u_f.device)
    return float((u_f.T @ u_f - eye).abs().max().item())


def load_basis_bf16(path: Path, shape: Tuple[int, int], device: torch.device) -> torch.Tensor:
    raw = Path(path).read_bytes()
    return _bf16_bytes_to_tensor(raw, shape, device=device).float()


def extend_basis_orthogonal(
    u_prev: torch.Tensor,
    new_vectors: Sequence[torch.Tensor],
    svd_tol: float = 1e-3,
    max_add: int = 8,
    verify_bf16_roundtrip: bool = True,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Extend an orthonormal basis U_prev [d, r] with orthogonalized SVD directions of new_vectors.

    Preserves span(U_prev) exactly in the first r columns, appends up to `max_add` residual
    orthonormal directions, and asserts max |U^T U - I| < 1e-3.
    """
    device = u_prev.device
    # Re-orthonormalize u_prev to machine precision in float32 (removes tiny bf16 quantization drift)
    u_base, _ = torch.linalg.qr(u_prev.detach().float().cpu(), mode="reduced")
    d, r_prev = u_base.shape

    residuals: List[torch.Tensor] = []
    residual_ratios: List[float] = []
    for vec in new_vectors:
        vf = vec.detach().float().cpu().reshape(-1)
        assert vf.shape[0] == d, f"Dimension mismatch: {vf.shape[0]} != {d}"
        nrm = float(vf.norm().item())
        if nrm < 1e-6:
            continue
        v_unit = vf / nrm
        proj = u_base @ (u_base.T @ v_unit)
        res = v_unit - proj
        res_nrm = float(res.norm().item())
        residual_ratios.append(res_nrm)
        if res_nrm > svd_tol:
            residuals.append(res / res_nrm)

    if not residuals:
        raise ValueError("No non-zero orthogonal residual directions found in new_vectors!")

    res_mat = torch.stack(residuals, dim=0)  # [N, d]
    _, s_vals, vh = torch.linalg.svd(res_mat, full_matrices=False)
    k_add = min(int((s_vals > svd_tol).sum().item()), max_add)
    assert k_add >= 1, "SVD of residuals produced 0 valid directions"

    # Append top k_add residual singular vectors with two-pass modified Gram-Schmidt against u_base
    cols = [u_base[:, j].clone() for j in range(r_prev)]
    added_svs: List[float] = []
    for i in range(k_add):
        cand = vh[i].clone()
        for _ in range(2):
            for c in cols:
                cand = cand - torch.dot(cand, c) * c
        cn = float(cand.norm().item())
        if cn > 1e-4:
            cols.append(cand / cn)
            added_svs.append(float(s_vals[i].item()))

    u_next_cpu = torch.stack(cols, dim=1)  # [d, r_prev + len(added_svs)]
    orth_err_fp32 = check_orthonormality(u_next_cpu)
    assert orth_err_fp32 < 1e-3, f"FP32 orthonormality failed: {orth_err_fp32}"

    orth_err_bf16 = None
    if verify_bf16_roundtrip:
        raw = _tensor_to_bf16_bytes(u_next_cpu)
        u_rt = _bf16_bytes_to_tensor(raw, tuple(u_next_cpu.shape), device=torch.device("cpu")).float()
        orth_err_bf16 = check_orthonormality(u_rt)
        assert orth_err_bf16 < 1e-3, f"BF16 round-trip orthonormality failed: {orth_err_bf16}"

    meta = {
        "prev_rank": int(r_prev),
        "added_cols": len(added_svs),
        "new_rank": int(u_next_cpu.shape[1]),
        "num_source_vectors": len(new_vectors),
        "source_residual_norm_ratios": [round(x, 4) for x in residual_ratios],
        "added_singular_values": [round(x, 4) for x in added_svs],
        "orth_err_fp32": orth_err_fp32,
        "orth_err_bf16_roundtrip": orth_err_bf16,
        "sha256_prefix": hashlib.sha256(_tensor_to_bf16_bytes(u_next_cpu)).hexdigest()[:16],
    }
    return u_next_cpu.to(device=device, dtype=torch.float32).contiguous(), meta
