from typing import Tuple

import torch

from .constants import DTYPE
from .projection import _trap_weights, rho_single_mu
from .temporal_basis import phi_caller


def _fit_coefficients_residual_batched(
    u_obs_single: torch.Tensor,
    mu_batch: torch.Tensor,
    N_proj: int,
    N_x_proj: int,
    t_grid: torch.Tensor,
    x_grid: torch.Tensor,
    basis_kind: str = "rho",
    ridge: float = 1e-10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if u_obs_single.dim() != 2:
        raise ValueError("u_obs_single must have shape (Nt, Nx).")
    if mu_batch.dim() != 1:
        raise ValueError("mu_batch must be a 1D tensor of candidate values.")
    if basis_kind != "rho":
        raise ValueError(f"Unsupported basis_kind={basis_kind}. Only 'rho' is available.")

    B = mu_batch.shape[0]
    U = u_obs_single
    U_b = U.unsqueeze(0).expand(B, -1, -1)

    R = rho_single_mu(mu_batch, N_proj, t_grid)  # (B, K_t, Nt)
    P = phi_caller("DD", torch.ones_like(mu_batch), N_x_proj, x_grid)  # (B, K_x, Nx)

    w_t = _trap_weights(t_grid)
    w_x = _trap_weights(x_grid)

    G_t = torch.einsum("bkt,t,blt->bkl", R, w_t, R)
    G_x = torch.einsum("bjx,x,blx->bjl", P, w_x, P)
    B_rhs = torch.einsum("bkt,t,btx,x,bjx->bkj", R, w_t, U_b, w_x, P)

    K_t = G_t.shape[-1]
    K_x = G_x.shape[-1]
    I_t = torch.eye(K_t, dtype=DTYPE, device=U.device).unsqueeze(0)
    I_x = torch.eye(K_x, dtype=DTYPE, device=U.device).unsqueeze(0)
    tr_t = torch.diagonal(G_t, dim1=-2, dim2=-1).sum(-1).clamp_min(1e-20) / max(K_t, 1)
    tr_x = torch.diagonal(G_x, dim1=-2, dim2=-1).sum(-1).clamp_min(1e-20) / max(K_x, 1)
    G_t_reg = G_t + ridge * tr_t.view(-1, 1, 1) * I_t
    G_x_reg = G_x + ridge * tr_x.view(-1, 1, 1) * I_x

    # Whitened solve via Cholesky factors for better numerical stability.
    L_t = torch.linalg.cholesky(G_t_reg)
    L_x = torch.linalg.cholesky(G_x_reg)

    # Left solve: G_t^{-1} B = L_t^{-T} L_t^{-1} B.
    Y = torch.linalg.solve_triangular(L_t, B_rhs, upper=False, left=True)
    Y = torch.linalg.solve_triangular(L_t.transpose(-1, -2), Y, upper=True, left=True)

    # Right solve: Y G_x^{-1} = (G_x^{-T} Y^T)^T with triangular solves.
    Z = torch.linalg.solve_triangular(L_x, Y.transpose(-1, -2), upper=False, left=True)
    C = torch.linalg.solve_triangular(L_x.transpose(-1, -2), Z, upper=True, left=True).transpose(-1, -2)

    U_hat = torch.einsum("bkt,bkj,bjx->btx", R, C, P)
    E = U_b - U_hat
    resid_sq = torch.einsum("t,btx,x,btx->b", w_t, E, w_x, E)
    return C, U_hat, resid_sq


def fit_coefficients_residual(
    u_obs_single: torch.Tensor,
    mu: torch.Tensor,
    N_proj: int,
    N_x_proj: int,
    t_grid: torch.Tensor,
    x_grid: torch.Tensor,
    basis_kind: str = "rho",
    ridge: float = 1e-10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if mu.numel() != 1:
        raise ValueError("mu must contain exactly one scalar.")
    C_b, U_hat_b, resid_b = _fit_coefficients_residual_batched(
        u_obs_single=u_obs_single,
        mu_batch=mu.reshape(1),
        N_proj=N_proj,
        N_x_proj=N_x_proj,
        t_grid=t_grid,
        x_grid=x_grid,
        basis_kind=basis_kind,
        ridge=ridge,
    )
    return C_b[0], U_hat_b[0], resid_b[0]


def residual_loss_for_mu_candidates(
    mu_candidates: torch.Tensor,
    u_obs_single: torch.Tensor,
    N_proj: int,
    N_x_proj: int,
    t_grid: torch.Tensor,
    x_grid: torch.Tensor,
    basis_kind: str = "rho",
    ridge: float = 1e-10,
) -> torch.Tensor:
    _, _, r2 = _fit_coefficients_residual_batched(
        u_obs_single=u_obs_single,
        mu_batch=mu_candidates.reshape(-1),
        N_proj=N_proj,
        N_x_proj=N_x_proj,
        t_grid=t_grid,
        x_grid=x_grid,
        basis_kind=basis_kind,
        ridge=ridge,
    )
    return r2


def estimate_mu_by_grid_search_residual(
    mu_candidates: torch.Tensor,
    u_obs_single: torch.Tensor,
    N_proj: int,
    N_x_proj: int,
    t_grid: torch.Tensor,
    x_grid: torch.Tensor,
    basis_kind: str = "rho",
    ridge: float = 1e-10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    loss = residual_loss_for_mu_candidates(
        mu_candidates=mu_candidates,
        u_obs_single=u_obs_single,
        N_proj=N_proj,
        N_x_proj=N_x_proj,
        t_grid=t_grid,
        x_grid=x_grid,
        basis_kind=basis_kind,
        ridge=ridge,
    )
    best = torch.argmin(loss)
    return mu_candidates[best], loss
