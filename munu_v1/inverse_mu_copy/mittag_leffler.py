import math
from typing import Dict, Optional, Tuple

import torch

from .constants import DTYPE

_STEHFEST_CACHE: dict[int, torch.Tensor] = {}


def _as_scalar_tensor(x: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(x):
        x = torch.tensor([x], dtype=DTYPE)
    x = x.to(dtype=DTYPE)
    if x.numel() != 1:
        raise ValueError("Expected a scalar tensor.")
    return x.reshape(())


def _inv_gamma_real_safe(x: torch.Tensor, pole_tol: float = 1e-12) -> torch.Tensor:
    """
    Numerically safe 1/Gamma(x) for real x:
      - returns 0 at poles (near non-positive integers)
      - keeps sign for negative non-integers
    """
    x = x.to(dtype=DTYPE)
    nearest_int = torch.round(x)
    near_pole = (x <= 0) & (torch.abs(x - nearest_int) <= pole_tol)

    inv_abs = torch.exp(-torch.lgamma(x))
    sign = torch.ones_like(x)
    neg = x < 0
    # For x in (-n, -(n-1)), sign(Gamma(x)) = (-1)^n with n = ceil(-x).
    n = torch.ceil(-x[neg]).to(torch.int64)
    sign_neg = torch.where((n % 2) == 0, torch.ones_like(n, dtype=DTYPE), -torch.ones_like(n, dtype=DTYPE))
    sign[neg] = sign_neg

    out = sign * inv_abs
    out[near_pole] = 0.0
    return out


def _stehfest_coefficients(n_terms: int, device: torch.device) -> torch.Tensor:
    """
    Coefficients for Gaver-Stehfest inverse Laplace.
    n_terms must be even.
    """
    if n_terms % 2 != 0:
        raise ValueError("n_terms must be even for Stehfest.")
    if n_terms <= 0:
        raise ValueError("n_terms must be positive.")
    if n_terms in _STEHFEST_CACHE:
        return _STEHFEST_CACHE[n_terms].to(device=device, dtype=DTYPE)

    n2 = n_terms // 2
    V = torch.zeros(n_terms, dtype=DTYPE, device=torch.device("cpu"))
    for k in range(1, n_terms + 1):
        j_lo = (k + 1) // 2
        j_hi = min(k, n2)
        s = 0.0
        for j in range(j_lo, j_hi + 1):
            num = (j ** n2) * math.factorial(2 * j)
            den = (
                math.factorial(n2 - j)
                * math.factorial(j)
                * math.factorial(j - 1)
                * math.factorial(k - j)
                * math.factorial(2 * j - k)
            )
            s += num / den
        V[k - 1] = ((-1.0) ** (k + n2)) * s

    _STEHFEST_CACHE[n_terms] = V
    return V.to(device=device, dtype=DTYPE)


def mittag_leffler_e11_neg_real_laplace(
    alpha: torch.Tensor,
    x: torch.Tensor,
    n_quad: int = 12,
    x_eps: float = 1e-30,
) -> torch.Tensor:
    """
    Inverse-Laplace evaluation for E_{alpha,1}(-x), x>=0.

    Uses pair:
      L_t{ E_{a,1}(-t^a) }(s) = s^{a-1} / (s^a + 1)
    and t = x^{1/a}, hence E_{a,1}(-x) = f(t).

    Numerical inversion: Gaver-Stehfest.
    """
    alpha = _as_scalar_tensor(alpha)
    a = float(alpha.item())
    if a <= 0.0:
        raise ValueError("alpha must satisfy alpha > 0.")

    x = x.to(dtype=DTYPE)
    out = torch.empty_like(x, dtype=DTYPE)

    # Exact branch for alpha = 1: E_{1,1}(-x) = exp(-x)
    if abs(a - 1.0) <= 1e-14:
        out.copy_(torch.exp(-x))
        return out

    mask0 = x <= x_eps
    if torch.any(mask0):
        out[mask0] = 1.0
    mask = ~mask0
    if not torch.any(mask):
        return out

    n_terms = int(n_quad)
    if n_terms % 2 != 0:
        n_terms += 1
    n_terms = max(8, min(20, n_terms))

    xm = x[mask].clamp_min(x_eps)
    t = torch.pow(xm, 1.0 / alpha).clamp_min(x_eps)

    V = _stehfest_coefficients(n_terms, device=x.device)  # (N,)
    k = torch.arange(1, n_terms + 1, dtype=DTYPE, device=x.device)
    ln2 = torch.log(torch.tensor(2.0, dtype=DTYPE, device=x.device))
    s = (k.unsqueeze(0) * ln2) / t.unsqueeze(1)  # (M, N)
    s_a = torch.pow(s, alpha)
    F = torch.pow(s, alpha - 1.0) / (s_a + 1.0)
    vals = (ln2 / t) * torch.sum(V.unsqueeze(0) * F, dim=1)
    out[mask] = vals
    return out


def mittag_leffler_eab_real(
    alpha: torch.Tensor,
    beta: torch.Tensor,
    z: torch.Tensor,
    eps: float = 2.22e-16,
    zeta: float = 0.9,
    max_terms_series: int = 2000,
    max_terms_asymptotic: int = 200,
    asymptotic_switch: Optional[float] = None,
) -> torch.Tensor:
    """
    Evaluate E_{alpha,beta}(z) for real z using an Algorithm-1-inspired strategy.

    Notes:
    - This implementation targets inverse-problem usage where z is typically real non-positive.
    - For |z| below switch: power series.
    - For |z| above switch: asymptotic expansion for |arg z| > alpha*pi.
    - The integral branch in Algorithm 1 is replaced by power-series branch for real-data workflow.
    """
    alpha = _as_scalar_tensor(alpha)
    beta = _as_scalar_tensor(beta)
    if alpha <= 0:
        raise ValueError("alpha must be positive.")

    z = z.to(dtype=DTYPE)
    z_shape = z.shape
    z = z.reshape(-1)
    out = torch.empty_like(z, dtype=DTYPE)

    if asymptotic_switch is None:
        asymptotic_switch = float(torch.floor(10.0 + 5.0 * alpha).item())

    # z == 0
    mask0 = z == 0
    if torch.any(mask0):
        out[mask0] = _inv_gamma_real_safe(beta.unsqueeze(0)).reshape(())

    # remaining points
    mask = ~mask0
    if not torch.any(mask):
        return out.reshape(z_shape)

    zr = z[mask]
    absz = torch.abs(zr)

    # small-to-mid region: series
    mask_series = absz < asymptotic_switch
    if torch.any(mask_series):
        zs = zr[mask_series]
        term0 = _inv_gamma_real_safe(beta.unsqueeze(0)).reshape(())
        series_sum = torch.ones_like(zs) * term0
        term = series_sum.clone()

        for k in range(1, max_terms_series + 1):
            kf = torch.tensor(float(k), dtype=DTYPE, device=zs.device)
            num = torch.lgamma(alpha * (kf - 1.0) + beta)
            den = torch.lgamma(alpha * kf + beta)
            ratio = torch.exp(num - den)
            term = term * zs * ratio
            series_sum = series_sum + term

            rel = torch.max(torch.abs(term)) / torch.max(torch.abs(series_sum)).clamp_min(1.0)
            if float(rel.item()) < eps:
                break

        out_idx = torch.where(mask)[0][mask_series]
        out[out_idx] = series_sum

    # large region: asymptotic for |arg z| > alpha*pi
    mask_asym = ~mask_series
    if torch.any(mask_asym):
        za = zr[mask_asym]
        asym_sum = torch.zeros_like(za)

        for k in range(1, max_terms_asymptotic + 1):
            kf = torch.tensor(float(k), dtype=DTYPE, device=za.device)
            inv_g = _inv_gamma_real_safe((beta - alpha * kf).unsqueeze(0)).reshape(())
            term = -(za ** (-kf)) * inv_g
            asym_sum = asym_sum + term

            rel = torch.max(torch.abs(term)) / torch.max(torch.abs(asym_sum)).clamp_min(1.0)
            if float(rel.item()) < eps:
                break

        out_idx = torch.where(mask)[0][mask_asym]
        out[out_idx] = asym_sum

    return out.reshape(z_shape)


def mittag_leffler_kernel_psi(
    mu: torch.Tensor,
    lambda_m: float,
    t_grid: torch.Tensor,
    nu: torch.Tensor | float = 0.0,
    eps: float = 2.22e-16,
    method: str = "laplace",
    n_quad_laplace: int = 12,
) -> torch.Tensor:
    """
    psi_{mu,nu}(t) = t^(mu+nu) * E_{mu, mu+nu+1}(-lambda_m * t^mu)
    """
    mu = _as_scalar_tensor(mu)
    nu = _as_scalar_tensor(torch.as_tensor(nu, dtype=DTYPE))
    if mu <= 0:
        raise ValueError("mu must be positive.")
    if nu < 0:
        raise ValueError("nu must be nonnegative.")
    if lambda_m <= 0:
        raise ValueError("lambda_m must be positive.")

    t = t_grid.to(dtype=DTYPE)
    out = torch.empty_like(t, dtype=DTYPE)
    mask0 = t <= 1e-30
    if torch.any(mask0):
        out[mask0] = 0.0
    mask = ~mask0
    if not torch.any(mask):
        return out

    n_terms = int(n_quad_laplace)
    if n_terms % 2 != 0:
        n_terms += 1
    n_terms = max(8, min(20, n_terms))

    tm = t[mask].clamp_min(1e-30)
    V = _stehfest_coefficients(n_terms, device=t.device)
    k = torch.arange(1, n_terms + 1, dtype=DTYPE, device=t.device)
    ln2 = torch.log(torch.tensor(2.0, dtype=DTYPE, device=t.device))
    s = (k.unsqueeze(0) * ln2) / tm.unsqueeze(1)  # (M, N)
    s_mu = torch.pow(s, mu)
    F = torch.pow(s, -nu - 1.0) / (s_mu + float(lambda_m))
    vals = (ln2 / tm) * torch.sum(V.unsqueeze(0) * F, dim=1)
    out[mask] = vals
    return out


def _time_weights(t_grid: torch.Tensor, weight_power: float = 1.0, t_eps: float = 1e-6) -> torch.Tensor:
    if t_eps <= 0.0:
        raise ValueError("t_eps must be positive.")
    w = 1.0 / (t_grid + t_eps) ** weight_power
    return w / torch.mean(w)


def fit_mittag_leffler_amplitude(
    u_m_t: torch.Tensor,
    psi_mu_t: torch.Tensor,
    t_grid: torch.Tensor,
    weight_power: float = 1.0,
    t_eps: float = 1e-6,
    denom_eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Solve min_c ||u_m - c psi_mu||_w^2.
    Returns:
      c_hat, weighted_residual_sq
    """
    if u_m_t.dim() != 1 or psi_mu_t.dim() != 1:
        raise ValueError("u_m_t and psi_mu_t must be 1D.")
    if u_m_t.numel() != psi_mu_t.numel() or u_m_t.numel() != t_grid.numel():
        raise ValueError("u_m_t, psi_mu_t, t_grid must share the same length.")

    w = _time_weights(t_grid.to(dtype=DTYPE), weight_power=weight_power, t_eps=t_eps)
    num = torch.sum(w * u_m_t * psi_mu_t)
    den = torch.sum(w * psi_mu_t * psi_mu_t) + denom_eps
    c_hat = num / den
    r = u_m_t - c_hat * psi_mu_t
    j_mu = torch.sum(w * r * r)
    return c_hat, j_mu


def mittag_leffler_mu_landscape_from_mode(
    u_m_t: torch.Tensor,
    t_grid: torch.Tensor,
    lambda_m: float,
    mu_candidates: torch.Tensor,
    weight_power: float = 1.0,
    t_eps: float = 1e-6,
    denom_eps: float = 1e-12,
    eps_ml: float = 2.22e-16,
    eval_method: str = "laplace",
    n_quad_laplace: int = 12,
) -> Dict[str, torch.Tensor]:
    """
    Compute J(mu) = min_c ||u_m - c psi_mu||_w^2 over a mu grid.
    """
    mu_candidates = mu_candidates.reshape(-1).to(dtype=DTYPE)
    if mu_candidates.numel() == 0:
        raise ValueError("mu_candidates must be non-empty.")
    if torch.any(mu_candidates <= 0):
        raise ValueError("mu_candidates must be positive.")

    j_vals = torch.empty_like(mu_candidates)
    c_vals = torch.empty_like(mu_candidates)
    best_fit = torch.empty((mu_candidates.shape[0], t_grid.numel()), dtype=DTYPE, device=t_grid.device)

    for i in range(mu_candidates.shape[0]):
        mu_i = mu_candidates[i]
        psi_i = mittag_leffler_kernel_psi(
            mu=mu_i,
            lambda_m=lambda_m,
            t_grid=t_grid,
            eps=eps_ml,
            method=eval_method,
            n_quad_laplace=n_quad_laplace,
        )
        if not torch.isfinite(psi_i).all():
            j_vals[i] = torch.tensor(float("inf"), dtype=DTYPE, device=t_grid.device)
            c_vals[i] = torch.tensor(float("nan"), dtype=DTYPE, device=t_grid.device)
            best_fit[i] = torch.zeros_like(t_grid, dtype=DTYPE, device=t_grid.device)
            continue
        c_i, j_i = fit_mittag_leffler_amplitude(
            u_m_t=u_m_t,
            psi_mu_t=psi_i,
            t_grid=t_grid,
            weight_power=weight_power,
            t_eps=t_eps,
            denom_eps=denom_eps,
        )
        if not torch.isfinite(j_i):
            j_vals[i] = torch.tensor(float("inf"), dtype=DTYPE, device=t_grid.device)
            c_vals[i] = torch.tensor(float("nan"), dtype=DTYPE, device=t_grid.device)
            best_fit[i] = torch.zeros_like(t_grid, dtype=DTYPE, device=t_grid.device)
            continue
        j_vals[i] = j_i
        c_vals[i] = c_i
        best_fit[i] = c_i * psi_i

    idx = int(torch.argmin(j_vals).item())
    return {
        "mu_grid": mu_candidates,
        "J_mu": j_vals,
        "c_hat": c_vals,
        "best_idx": torch.tensor(idx, dtype=torch.int64, device=t_grid.device),
        "u_fit_all": best_fit,
    }


def mittag_leffler_mu_nu_landscape_from_mode(
    u_m_t: torch.Tensor,
    t_grid: torch.Tensor,
    lambda_m: float,
    mu_candidates: torch.Tensor,
    nu_candidates: torch.Tensor,
    weight_power: float = 1.0,
    t_eps: float = 1e-6,
    denom_eps: float = 1e-12,
    eps_ml: float = 2.22e-16,
    eval_method: str = "laplace",
    n_quad_laplace: int = 12,
) -> Dict[str, torch.Tensor]:
    mu_candidates = mu_candidates.reshape(-1).to(dtype=DTYPE)
    nu_candidates = nu_candidates.reshape(-1).to(dtype=DTYPE)
    if mu_candidates.numel() == 0:
        raise ValueError("mu_candidates must be non-empty.")
    if nu_candidates.numel() == 0:
        raise ValueError("nu_candidates must be non-empty.")
    if torch.any(mu_candidates <= 0):
        raise ValueError("mu_candidates must be positive.")
    if torch.any(nu_candidates < 0):
        raise ValueError("nu_candidates must be nonnegative.")

    shape = (mu_candidates.numel(), nu_candidates.numel())
    j_vals = torch.empty(shape, dtype=DTYPE, device=t_grid.device)
    c_vals = torch.empty(shape, dtype=DTYPE, device=t_grid.device)
    best_fit = torch.empty(shape + (t_grid.numel(),), dtype=DTYPE, device=t_grid.device)

    for i in range(mu_candidates.shape[0]):
        mu_i = mu_candidates[i]
        for j in range(nu_candidates.shape[0]):
            nu_j = nu_candidates[j]
            psi_ij = mittag_leffler_kernel_psi(
                mu=mu_i,
                nu=nu_j,
                lambda_m=lambda_m,
                t_grid=t_grid,
                eps=eps_ml,
                method=eval_method,
                n_quad_laplace=n_quad_laplace,
            )
            if not torch.isfinite(psi_ij).all():
                j_vals[i, j] = torch.tensor(float("inf"), dtype=DTYPE, device=t_grid.device)
                c_vals[i, j] = torch.tensor(float("nan"), dtype=DTYPE, device=t_grid.device)
                best_fit[i, j] = torch.zeros_like(t_grid, dtype=DTYPE, device=t_grid.device)
                continue
            c_ij, j_ij = fit_mittag_leffler_amplitude(
                u_m_t=u_m_t,
                psi_mu_t=psi_ij,
                t_grid=t_grid,
                weight_power=weight_power,
                t_eps=t_eps,
                denom_eps=denom_eps,
            )
            if not torch.isfinite(j_ij):
                j_vals[i, j] = torch.tensor(float("inf"), dtype=DTYPE, device=t_grid.device)
                c_vals[i, j] = torch.tensor(float("nan"), dtype=DTYPE, device=t_grid.device)
                best_fit[i, j] = torch.zeros_like(t_grid, dtype=DTYPE, device=t_grid.device)
                continue
            j_vals[i, j] = j_ij
            c_vals[i, j] = c_ij
            best_fit[i, j] = c_ij * psi_ij

    flat_idx = int(torch.argmin(j_vals.reshape(-1)).item())
    best_i = flat_idx // nu_candidates.numel()
    best_j = flat_idx % nu_candidates.numel()
    return {
        "mu_grid": mu_candidates,
        "nu_grid": nu_candidates,
        "J_mu_nu": j_vals,
        "c_hat": c_vals,
        "best_idx_mu": torch.tensor(best_i, dtype=torch.int64, device=t_grid.device),
        "best_idx_nu": torch.tensor(best_j, dtype=torch.int64, device=t_grid.device),
        "u_fit_all": best_fit,
    }
