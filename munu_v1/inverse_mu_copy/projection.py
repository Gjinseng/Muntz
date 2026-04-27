from typing import Optional

import torch

from .constants import DTYPE
from .operators import build_M
from .quadrature import torch_gauss_jacobi
from .temporal_basis import j_caller, rho_caller


def _trap_weights(grid: torch.Tensor) -> torch.Tensor:
    d = grid[1:] - grid[:-1]
    w = torch.zeros_like(grid)
    w[1:-1] = 0.5 * (d[:-1] + d[1:])
    w[0] = 0.5 * d[0]
    w[-1] = 0.5 * d[-1]
    return w


def _interp1d_batch(values: torch.Tensor, grid: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    # values: (B, M, T), grid: (T,), query: (B, Q) -> (B, M, Q)
    q = query.clamp(min=grid[0], max=grid[-1])
    idx1 = torch.searchsorted(grid, q, right=True).clamp(min=1, max=grid.numel() - 1)
    idx0 = idx1 - 1
    g0 = grid[idx0]
    g1 = grid[idx1]
    alpha = (q - g0) / (g1 - g0 + 1e-14)

    M = values.shape[1]
    i0 = idx0.unsqueeze(1).expand(-1, M, -1)
    i1 = idx1.unsqueeze(1).expand(-1, M, -1)
    v0 = torch.gather(values, 2, i0)
    v1 = torch.gather(values, 2, i1)
    return v0 + alpha.unsqueeze(1) * (v1 - v0)


def _rhs_jacobi_moments(u_m_t: torch.Tensor, mu: torch.Tensor, N_proj: int, M_quad: int, t_grid: torch.Tensor) -> torch.Tensor:
    # <u_m, rho_i> = sum_k [1/(mu*2^(1/mu+1))] w_k^{0,1/mu} J_i(y_k) u_m(t_k),
    # y_k,w_k from Gauss-Jacobi(0,1/mu), t_k=((1+y_k)/2)^(1/mu).
    y, w = torch_gauss_jacobi(torch.zeros_like(mu), 1.0 / mu, M_quad)
    t_nodes = ((y + 1.0) / 2.0) ** (1.0 / mu).unsqueeze(-1)
    u_nodes = _interp1d_batch(u_m_t, t_grid, t_nodes)
    J = j_caller(mu, mu, N_proj, y)
    const = 1.0 / (mu * 2.0 ** (1.0 / mu + 1.0))
    return torch.einsum("b,bk,bik,bmk->bmi", const, w, J, u_nodes)


def _rhs_trap_moments(u_m_t: torch.Tensor, rho_eval: torch.Tensor, t_grid: torch.Tensor) -> torch.Tensor:
    w_t = _trap_weights(t_grid)
    return torch.einsum("bmt,bkt,t->bmk", u_m_t, rho_eval, w_t)


def project_to_low_spatial_modes(u_obs: torch.Tensor, x_grid: torch.Tensor, M_modes: int) -> torch.Tensor:
    modes = torch.arange(1, M_modes + 1, dtype=DTYPE, device=u_obs.device)
    basis = torch.sin(torch.einsum("m,x->mx", modes * torch.pi, (x_grid + 1) / 2))
    w_x = _trap_weights(x_grid)
    return torch.einsum("btx,mx,x->bmt", u_obs, basis, w_x)


def convection_diffusion_eigenbasis(x_grid: torch.Tensor, M_modes: int) -> torch.Tensor:
    # g_m(x) = exp(-x/2) * sin((x+1) * m*pi/2), m=1..M_modes
    modes = torch.arange(1, M_modes + 1, dtype=DTYPE, device=x_grid.device)
    phase = torch.einsum("m,x->mx", modes * (torch.pi / 2.0), x_grid + 1.0)
    return torch.exp(-0.5 * x_grid).unsqueeze(0) * torch.sin(phase)


def gauss_legendre_nodes_weights(num_nodes: int, device: Optional[torch.device] = None) -> tuple[torch.Tensor, torch.Tensor]:
    if num_nodes <= 0:
        raise ValueError("num_nodes must be positive.")
    if device is None:
        device = torch.device("cpu")
    zero = torch.zeros(1, dtype=DTYPE, device=device)
    x_nodes, w_nodes = torch_gauss_jacobi(zero, zero, num_nodes)
    return x_nodes[0], w_nodes[0]


def project_to_cd_eigenmodes_from_samples(
    u_obs: torch.Tensor,
    x_grid: torch.Tensor,
    M_modes: int,
    x_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Spatial mode extraction by quadrature:
        u_m(t) ~= sum_k w_k u(t, x_k) g_m(x_k)
    where g_m are eigenfunctions of g'' + g' with homogeneous Dirichlet BC.

    Inputs:
      u_obs: (B, Nt, Nx) or (Nt, Nx)
      x_grid: (Nx,)
      x_weights: (Nx,), quadrature weights. If None, trapezoidal weights on x_grid.
    Returns:
      (B, M_modes, Nt) for batched input, or (M_modes, Nt) for single sample.
    """
    single = False
    if u_obs.dim() == 2:
        u_obs = u_obs.unsqueeze(0)
        single = True
    elif u_obs.dim() != 3:
        raise ValueError("u_obs must have shape (Nt, Nx) or (B, Nt, Nx).")

    if x_grid.dim() != 1:
        raise ValueError("x_grid must be 1D.")
    if u_obs.shape[-1] != x_grid.numel():
        raise ValueError("The last dimension of u_obs must match x_grid size.")

    if x_weights is None:
        x_weights = _trap_weights(x_grid)
    if x_weights.dim() != 1 or x_weights.numel() != x_grid.numel():
        raise ValueError("x_weights must be 1D with the same length as x_grid.")

    g = convection_diffusion_eigenbasis(x_grid, M_modes)  # (M, Nx)
    u_modes = torch.einsum("btx,mx,x->bmt", u_obs, g, x_weights)
    if single:
        return u_modes[0]
    return u_modes


def weighted_time_fit_mode_for_lambdas(
    u_m_t: torch.Tensor,
    mu_hidden: torch.Tensor,
    lambda_candidates: torch.Tensor,
    N_proj: int,
    t_grid: torch.Tensor,
    ridge: float = 1e-10,
    weight_power: float = 1.0,
    t_eps: float = 1e-4,
    return_diagnostics: bool = False,
):
    """
    Weighted L2 projection of one 1D mode curve onto span{rho_i(mu_hidden, lambda)}.

    Minimizes for each lambda:
      sum_t w(t) |u_m(t) - sum_i c_i rho_i(mu_hidden, lambda; t)|^2
    with w(t) proportional to 1/(t+t_eps)^weight_power.

    Returns:
      coeffs: (L, N_proj+1)
      recon: (L, T)
      resid_sq: (L,)
      diagnostics (optional): dict containing
        - "cond_G": condition number of unregularized Gram matrix G (L,)
        - "sigma_min_G": smallest singular value of G (L,)
        - "sigma_max_G": largest singular value of G (L,)
        - "cond_G_reg": condition number of regularized G_reg (L,)
        - "sigma_min_G_reg": smallest singular value of G_reg (L,)
        - "sigma_max_G_reg": largest singular value of G_reg (L,)
    """
    if u_m_t.dim() != 1:
        raise ValueError("u_m_t must be 1D with shape (T,).")
    if t_grid.dim() != 1:
        raise ValueError("t_grid must be 1D.")
    if u_m_t.numel() != t_grid.numel():
        raise ValueError("u_m_t and t_grid must have the same length.")
    if N_proj < 0:
        raise ValueError("N_proj must be non-negative.")
    if t_eps <= 0.0:
        raise ValueError("t_eps must be positive.")
    if mu_hidden.numel() != 1:
        raise ValueError("mu_hidden must be a scalar tensor.")

    lam = lambda_candidates.reshape(-1)
    if lam.numel() == 0:
        raise ValueError("lambda_candidates must be non-empty.")

    L = lam.shape[0]
    mu_b = mu_hidden.reshape(1).expand(L)
    rho = rho_caller(mu_b, lam, N_proj, t_grid)  # (L, K, T)
    u = u_m_t.reshape(1, -1).expand(L, -1)  # (L, T)

    w = 1.0 / (t_grid + t_eps) ** weight_power
    w = w / torch.mean(w)
    ws = torch.sqrt(w).reshape(1, -1)  # (1, T)

    A = rho * ws.unsqueeze(1)  # (L, K, T)
    y = u * ws  # (L, T)

    G = torch.einsum("lkt,ljt->lkj", A, A)  # (L, K, K)
    rhs = torch.einsum("lkt,lt->lk", A, y)  # (L, K)

    K = G.shape[-1]
    I = torch.eye(K, dtype=G.dtype, device=G.device).unsqueeze(0)
    tr = torch.diagonal(G, dim1=-2, dim2=-1).sum(-1).clamp_min(1e-20) / max(K, 1)
    G_reg = G + ridge * tr.view(-1, 1, 1) * I
    coeffs = torch.linalg.solve(G_reg, rhs.unsqueeze(-1)).squeeze(-1)  # (L, K)

    recon = torch.einsum("lk,lkt->lt", coeffs, rho)
    err = u - recon
    resid_sq = torch.einsum("t,lt,lt->l", w, err, err)
    if not return_diagnostics:
        return coeffs, recon, resid_sq

    sv_G = torch.linalg.svdvals(G)
    smax_G = sv_G[:, 0]
    smin_G = sv_G[:, -1]
    cond_G = smax_G / smin_G.clamp_min(1e-300)

    sv_G_reg = torch.linalg.svdvals(G_reg)
    smax_G_reg = sv_G_reg[:, 0]
    smin_G_reg = sv_G_reg[:, -1]
    cond_G_reg = smax_G_reg / smin_G_reg.clamp_min(1e-300)

    diag = {
        "cond_G": cond_G,
        "sigma_min_G": smin_G,
        "sigma_max_G": smax_G,
        "cond_G_reg": cond_G_reg,
        "sigma_min_G_reg": smin_G_reg,
        "sigma_max_G_reg": smax_G_reg,
    }
    return coeffs, recon, resid_sq, diag


def rho_single_mu(mu: torch.Tensor, N_proj: int, t_grid: torch.Tensor) -> torch.Tensor:
    b = mu
    lamda = mu
    return rho_caller(b, lamda, N_proj, t_grid)


def compute_temporal_coeffs(
    u_m_t: torch.Tensor,
    rho_eval: torch.Tensor,
    t_grid: torch.Tensor,
    mu: Optional[torch.Tensor] = None,
    M_quad: int = 128,
    rhs_rule: str = "jacobi",
) -> torch.Tensor:
    if rhs_rule not in {"jacobi", "trap"}:
        raise ValueError(f"Unsupported rhs_rule={rhs_rule}. Use 'jacobi' or 'trap'.")

    if rhs_rule == "trap":
        return _rhs_trap_moments(u_m_t, rho_eval, t_grid)

    if mu is None:
        raise ValueError("rhs_rule='jacobi' requires mu.")

    if mu.dim() == 0:
        mu = mu.reshape(1)
    B = rho_eval.shape[0]
    if mu.numel() == 1 and B > 1:
        mu = mu.expand(B)
    if mu.shape[0] != B:
        raise ValueError(f"mu batch ({mu.shape[0]}) must match rho_eval batch ({B}).")
    N_proj = rho_eval.shape[1] - 1
    return _rhs_jacobi_moments(u_m_t, mu, N_proj, M_quad, t_grid)


def compute_temporal_coeffs_gram(
    u_m_t: torch.Tensor,
    rho_eval: torch.Tensor,
    t_grid: torch.Tensor,
    mu: Optional[torch.Tensor] = None,
    M_quad: int = 128,
    diagonal_only: bool = True,
    ridge: float = 1e-12,
    rhs_rule: str = "jacobi",
) -> torch.Tensor:
    if mu is None:
        raise ValueError("compute_temporal_coeffs_gram now requires mu to assemble G via Jacobi quadrature (build_M).")
    if rhs_rule not in {"jacobi", "trap"}:
        raise ValueError(f"Unsupported rhs_rule={rhs_rule}. Use 'jacobi' or 'trap'.")

    if mu.dim() == 0:
        mu = mu.reshape(1)
    B = rho_eval.shape[0]
    if mu.numel() == 1 and B > 1:
        mu = mu.expand(B)
    if mu.shape[0] != B:
        raise ValueError(f"mu batch ({mu.shape[0]}) must match rho_eval batch ({B}).")

    N_proj = rho_eval.shape[1] - 1
    G = build_M(mu, mu, N_proj, M_quad)

    if rhs_rule == "jacobi":
        rhs = _rhs_jacobi_moments(u_m_t, mu, N_proj, M_quad, t_grid)
    else:
        rhs = _rhs_trap_moments(u_m_t, rho_eval, t_grid)

    K = G.shape[-1]
    tr = torch.diagonal(G, dim1=-2, dim2=-1).sum(-1).clamp_min(1e-20) / max(K, 1)

    if diagonal_only:
        d = torch.diagonal(G, dim1=-2, dim2=-1)
        d_reg = d + ridge * tr.unsqueeze(-1)
        return rhs / d_reg.unsqueeze(1)

    I = torch.eye(K, dtype=G.dtype, device=G.device).unsqueeze(0)
    G_reg = G + ridge * tr.view(-1, 1, 1) * I
    return torch.linalg.solve(G_reg.unsqueeze(1), rhs.unsqueeze(-1)).squeeze(-1)
