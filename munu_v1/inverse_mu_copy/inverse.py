from typing import Dict, Tuple

import torch

from .config import InverseMuConfig
from .constants import DEVICE, DTYPE
from .forward import solve_forward_for_u, solve_forward_for_u_warped_power_sine, solve_forward_for_u_warped_sine
from .losses import weighted_decay_loss
from .projection import compute_temporal_coeffs_gram, gauss_legendre_nodes_weights, project_to_low_spatial_modes, rho_single_mu

DEFAULT_DECAY_BETA = 0.10
DEFAULT_DECAY_REG_LAMBDA = 0.0


def generate_synthetic_observation(
    mu_true: torch.Tensor,
    sigma: torch.Tensor,
    cfg: InverseMuConfig,
    seed: int = 0,
    x_rule: str = "uniform",
) -> Dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    t_grid = torch.linspace(1e-6, 1.0, cfg.t_num, dtype=DTYPE, device=DEVICE)
    if x_rule == "uniform":
        x_grid = torch.linspace(-1.0, 1.0, cfg.x_num, dtype=DTYPE, device=DEVICE)
        x_weights = torch.empty(0, dtype=DTYPE, device=DEVICE)
    elif x_rule in {"gauss_legendre", "gl"}:
        x_grid, x_weights = gauss_legendre_nodes_weights(cfg.x_num, device=torch.device(DEVICE))
    else:
        raise ValueError("x_rule must be one of {'uniform', 'gauss_legendre', 'gl'}.")

    u_clean = solve_forward_for_u(mu_true, sigma, cfg.N_t, cfg.N_x, cfg.M_quad_t, cfg.M_quad_x, t_grid, x_grid)
    noise = cfg.noise_std * torch.randn_like(u_clean)
    u_obs = u_clean + noise
    return {"u_clean": u_clean, "u_obs": u_obs, "t_grid": t_grid, "x_grid": x_grid, "x_weights": x_weights}


def generate_synthetic_observation_warped(
    mu_true: torch.Tensor,
    nu: torch.Tensor,
    omega: torch.Tensor,
    kappa: torch.Tensor,
    amp: torch.Tensor,
    cfg: InverseMuConfig,
    seed: int = 0,
    x_rule: str = "uniform",
) -> Dict[str, torch.Tensor]:
    """
    Synthetic observation for warped RHS:
      f(t, x) = amp * t^nu * sin(omega*x + kappa*x^3).
    """
    if omega.shape != mu_true.shape or kappa.shape != mu_true.shape or amp.shape != mu_true.shape or nu.shape != mu_true.shape:
        raise ValueError("nu, omega, kappa, amp must have the same shape as mu_true (B,).")

    torch.manual_seed(seed)
    t_grid = torch.linspace(1e-6, 1.0, cfg.t_num, dtype=DTYPE, device=DEVICE)
    if x_rule == "uniform":
        x_grid = torch.linspace(-1.0, 1.0, cfg.x_num, dtype=DTYPE, device=DEVICE)
        x_weights = torch.empty(0, dtype=DTYPE, device=DEVICE)
    elif x_rule in {"gauss_legendre", "gl"}:
        x_grid, x_weights = gauss_legendre_nodes_weights(cfg.x_num, device=torch.device(DEVICE))
    else:
        raise ValueError("x_rule must be one of {'uniform', 'gauss_legendre', 'gl'}.")

    u_unit = solve_forward_for_u_warped_power_sine(
        mu=mu_true,
        nu=nu,
        omega=omega,
        kappa=kappa,
        N_t=cfg.N_t,
        N_x=cfg.N_x,
        M1=cfg.M_quad_t,
        M2=cfg.M_quad_x,
        t_grid=t_grid,
        x_grid=x_grid,
    )
    u_clean = amp.reshape(-1, 1, 1) * u_unit
    noise = cfg.noise_std * torch.randn_like(u_clean)
    u_obs = u_clean + noise
    return {"u_clean": u_clean, "u_obs": u_obs, "t_grid": t_grid, "x_grid": x_grid, "x_weights": x_weights}


def evaluate_loss_for_mu_candidates(mu_candidates: torch.Tensor, u_obs: torch.Tensor, t_grid: torch.Tensor, x_grid: torch.Tensor, cfg: InverseMuConfig) -> torch.Tensor:
    if u_obs.shape[0] != 1:
        raise ValueError("evaluate_loss_for_mu_candidates expects a single observed sample with shape (1, Nt, Nx).")
    u_modes = project_to_low_spatial_modes(u_obs, x_grid, cfg.M_modes)
    rho = rho_single_mu(mu_candidates, cfg.N_proj, t_grid)
    coeffs = compute_temporal_coeffs_gram(
        u_modes.expand(mu_candidates.shape[0], -1, -1),
        rho,
        t_grid,
        mu=mu_candidates,
        M_quad=cfg.M_quad_t,
        diagonal_only=True,
    )
    return weighted_decay_loss(
        coeffs,
        DEFAULT_DECAY_BETA,
        DEFAULT_DECAY_REG_LAMBDA,
        mu_candidates,
    )


def estimate_mu_by_grid_search(mu_candidates: torch.Tensor, u_obs_single: torch.Tensor, t_grid: torch.Tensor, x_grid: torch.Tensor, cfg: InverseMuConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    losses = []
    for i in range(mu_candidates.shape[0]):
        mu_i = mu_candidates[i : i + 1]
        loss_i = evaluate_loss_for_mu_candidates(mu_i, u_obs_single.unsqueeze(0), t_grid, x_grid, cfg)
        losses.append(loss_i.squeeze(0))
    loss = torch.stack(losses, dim=0)
    best = torch.argmin(loss)
    return mu_candidates[best], loss
