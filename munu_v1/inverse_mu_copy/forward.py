import torch

from .operators import get_system_matrix
from .quadrature import torch_gauss_jacobi
from .temporal_basis import j_caller, phi_caller, rho_caller


def build_rhs_sine_ab(
    mu: torch.Tensor,
    a: torch.Tensor,
    b_phase: torch.Tensor,
    N_t: int,
    N_x: int,
    M1: int,
    M2: int,
    *,
    detach_quadrature: bool = False,
) -> torch.Tensor:
    """
    Build RHS tensor for forcing f(x) = sin(a*x + b_phase), time-independent.
    Shapes:
      mu, a, b_phase: (B,)
      output: (B, N_t+1, N_x-1)
    """
    if a.shape != mu.shape or b_phase.shape != mu.shape:
        raise ValueError("a and b_phase must match mu shape (B,).")

    b = mu
    lamda = mu
    x_bl, w_bl = torch_gauss_jacobi(torch.zeros_like(mu), torch.zeros_like(mu), M1, detach=detach_quadrature)
    y_bk, w_bk = torch_gauss_jacobi(torch.zeros_like(mu), (b + 1) / lamda - 1, M2, detach=detach_quadrature)

    Psi_bjl = phi_caller("DD", torch.ones_like(mu), N_x, x_bl)
    f_x = torch.sin(a.unsqueeze(-1) * x_bl + b_phase.unsqueeze(-1))
    x_side = torch.einsum("bl,bjl,bl->bj", f_x, Psi_bjl, w_bl)

    J_bik = j_caller(b, lamda, N_t, y_bk)
    const_b = 1 / (lamda * 2 ** ((b + 1) / lamda))
    y_side = torch.einsum("b,bik,bk->bi", const_b, J_bik, w_bk)
    return torch.einsum("bj,bi->bij", x_side, y_side)


def build_rhs_warped_sine(
    mu: torch.Tensor,
    omega: torch.Tensor,
    kappa: torch.Tensor,
    N_t: int,
    N_x: int,
    M1: int,
    M2: int,
    *,
    detach_quadrature: bool = False,
) -> torch.Tensor:
    """
    Build RHS tensor for forcing
      f(x) = sin(omega * x + kappa * x^3),
    time-independent.
    Shapes:
      mu, omega, kappa: (B,)
      output: (B, N_t+1, N_x-1)
    """
    if omega.shape != mu.shape or kappa.shape != mu.shape:
        raise ValueError("omega and kappa must match mu shape (B,).")

    b = mu
    lamda = mu
    x_bl, w_bl = torch_gauss_jacobi(torch.zeros_like(mu), torch.zeros_like(mu), M1, detach=detach_quadrature)
    y_bk, w_bk = torch_gauss_jacobi(torch.zeros_like(mu), (b + 1) / lamda - 1, M2, detach=detach_quadrature)

    Psi_bjl = phi_caller("DD", torch.ones_like(mu), N_x, x_bl)
    f_x = torch.sin(omega.unsqueeze(-1) * x_bl + kappa.unsqueeze(-1) * (x_bl**3))
    x_side = torch.einsum("bl,bjl,bl->bj", f_x, Psi_bjl, w_bl)

    J_bik = j_caller(b, lamda, N_t, y_bk)
    const_b = 1 / (lamda * 2 ** ((b + 1) / lamda))
    y_side = torch.einsum("b,bik,bk->bi", const_b, J_bik, w_bk)
    return torch.einsum("bj,bi->bij", x_side, y_side)


def build_rhs_warped_power_sine(
    mu: torch.Tensor,
    nu: torch.Tensor,
    omega: torch.Tensor,
    kappa: torch.Tensor,
    N_t: int,
    N_x: int,
    M1: int,
    M2: int,
    *,
    detach_quadrature: bool = False,
) -> torch.Tensor:
    """
    Build RHS tensor for forcing
      f(t, x) = t^nu * sin(omega * x + kappa * x^3),
    using separated quadrature with a singularity-adapted temporal rule:
      F_ij = (int_0^1 t^nu rho_i(t) dt) * (int_{-1}^1 sin(...) psi_j(x) dx).
    """
    if omega.shape != mu.shape or kappa.shape != mu.shape or nu.shape != mu.shape:
        raise ValueError("nu, omega and kappa must match mu shape (B,).")

    basis_b = mu + nu
    y_t, w_t = torch_gauss_jacobi(torch.zeros_like(mu), (basis_b + nu + 1.0) / mu - 1.0, M2, detach=detach_quadrature)
    J_t = j_caller(basis_b, mu, N_t, y_t)
    const_t = 1.0 / (mu * 2.0 ** ((basis_b + nu + 1.0) / mu))
    t_side = torch.einsum("b,bik,bk->bi", const_t, J_t, w_t)

    x_nodes, w_x = torch_gauss_jacobi(torch.zeros_like(mu), torch.zeros_like(mu), M1, detach=detach_quadrature)
    psi = phi_caller("DD", torch.ones_like(mu), N_x, x_nodes)
    f_x = torch.sin(omega.unsqueeze(-1) * x_nodes + kappa.unsqueeze(-1) * (x_nodes**3))
    x_side = torch.einsum("bk,bjk,bk->bj", f_x, psi, w_x)
    return torch.einsum("bi,bj->bij", t_side, x_side)


def build_rhs_warped_power_sine_legacy(
    mu: torch.Tensor,
    nu: torch.Tensor,
    omega: torch.Tensor,
    kappa: torch.Tensor,
    N_t: int,
    N_x: int,
    M1: int,
    M2: int,
    *,
    detach_quadrature: bool = False,
) -> torch.Tensor:
    """
    Build RHS tensor for forcing
      f(t, x) = t^nu * sin(omega * x + kappa * x^3),
    using the original transformed-quadrature assembly.
    """
    if omega.shape != mu.shape or kappa.shape != mu.shape or nu.shape != mu.shape:
        raise ValueError("nu, omega and kappa must match mu shape (B,).")

    b = mu + nu
    lamda = mu
    x_bl, w_bl = torch_gauss_jacobi(torch.zeros_like(mu), torch.zeros_like(mu), M1, detach=detach_quadrature)
    y_bk, w_bk = torch_gauss_jacobi(torch.zeros_like(mu), (b + nu + 1.0) / lamda - 1, M2, detach=detach_quadrature)

    Psi_bjl = phi_caller("DD", torch.ones_like(mu), N_x, x_bl)
    f_x = torch.sin(omega.unsqueeze(-1) * x_bl + kappa.unsqueeze(-1) * (x_bl**3))
    x_side = torch.einsum("bl,bjl,bl->bj", f_x, Psi_bjl, w_bl)

    J_bik = j_caller(b, lamda, N_t, y_bk)
    const_b = 1 / (lamda * 2 ** ((b + nu + 1.0) / lamda))
    y_side = torch.einsum("b,bik,bk->bi", const_b, J_bik, w_bk)
    return torch.einsum("bj,bi->bij", x_side, y_side)


def build_rhs_sine(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    N_t: int,
    N_x: int,
    M1: int,
    M2: int,
    *,
    detach_quadrature: bool = False,
) -> torch.Tensor:
    return build_rhs_sine_ab(
        mu=mu,
        a=sigma,
        b_phase=torch.zeros_like(mu),
        N_t=N_t,
        N_x=N_x,
        M1=M1,
        M2=M2,
        detach_quadrature=detach_quadrature,
    )


def solve_forward_for_u(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    N_t: int,
    N_x: int,
    M1: int,
    M2: int,
    t_grid: torch.Tensor,
    x_grid: torch.Tensor,
    *,
    detach_quadrature: bool = False,
) -> torch.Tensor:
    A = get_system_matrix(mu, N_t, N_x, M1, M2, detach_quadrature=detach_quadrature)
    F = build_rhs_sine(mu, sigma, N_t, N_x, M1, M2, detach_quadrature=detach_quadrature).reshape(mu.shape[0], -1)
    coeff = torch.linalg.solve(A, F).reshape(mu.shape[0], N_t + 1, N_x - 1)
    rho = rho_caller(mu, mu, N_t, t_grid)
    psi = phi_caller("DD", torch.ones_like(mu), N_x, x_grid)
    return torch.einsum("bik,bjl,bij->bkl", rho, psi, coeff)


def solve_forward_for_u_sine_ab(
    mu: torch.Tensor,
    a: torch.Tensor,
    b_phase: torch.Tensor,
    N_t: int,
    N_x: int,
    M1: int,
    M2: int,
    t_grid: torch.Tensor,
    x_grid: torch.Tensor,
    *,
    detach_quadrature: bool = False,
) -> torch.Tensor:
    A = get_system_matrix(mu, N_t, N_x, M1, M2, detach_quadrature=detach_quadrature)
    F = build_rhs_sine_ab(mu, a, b_phase, N_t, N_x, M1, M2, detach_quadrature=detach_quadrature).reshape(mu.shape[0], -1)
    coeff = torch.linalg.solve(A, F).reshape(mu.shape[0], N_t + 1, N_x - 1)
    rho = rho_caller(mu, mu, N_t, t_grid)
    psi = phi_caller("DD", torch.ones_like(mu), N_x, x_grid)
    return torch.einsum("bik,bjl,bij->bkl", rho, psi, coeff)


def solve_forward_for_u_warped_sine(
    mu: torch.Tensor,
    omega: torch.Tensor,
    kappa: torch.Tensor,
    N_t: int,
    N_x: int,
    M1: int,
    M2: int,
    t_grid: torch.Tensor,
    x_grid: torch.Tensor,
    *,
    detach_quadrature: bool = False,
) -> torch.Tensor:
    A = get_system_matrix(mu, N_t, N_x, M1, M2, detach_quadrature=detach_quadrature)
    F = build_rhs_warped_sine(mu, omega, kappa, N_t, N_x, M1, M2, detach_quadrature=detach_quadrature).reshape(mu.shape[0], -1)
    coeff = torch.linalg.solve(A, F).reshape(mu.shape[0], N_t + 1, N_x - 1)
    rho = rho_caller(mu, mu, N_t, t_grid)
    psi = phi_caller("DD", torch.ones_like(mu), N_x, x_grid)
    return torch.einsum("bik,bjl,bij->bkl", rho, psi, coeff)


def solve_forward_for_u_warped_power_sine(
    mu: torch.Tensor,
    nu: torch.Tensor,
    omega: torch.Tensor,
    kappa: torch.Tensor,
    N_t: int,
    N_x: int,
    M1: int,
    M2: int,
    t_grid: torch.Tensor,
    x_grid: torch.Tensor,
    *,
    detach_quadrature: bool = False,
) -> torch.Tensor:
    basis_b = mu + nu
    from .operators import get_system_matrix_parametric

    A = get_system_matrix_parametric(
        b=basis_b,
        lamda=mu,
        mu=mu,
        N_t=N_t,
        N_x=N_x,
        M1=M1,
        M2=M2,
        detach_quadrature=detach_quadrature,
    )
    F = build_rhs_warped_power_sine(
        mu,
        nu,
        omega,
        kappa,
        N_t,
        N_x,
        M1,
        M2,
        detach_quadrature=detach_quadrature,
    ).reshape(mu.shape[0], -1)
    coeff = torch.linalg.solve(A, F).reshape(mu.shape[0], N_t + 1, N_x - 1)
    rho = rho_caller(basis_b, mu, N_t, t_grid)
    psi = phi_caller("DD", torch.ones_like(mu), N_x, x_grid)
    return torch.einsum("bik,bjl,bij->bkl", rho, psi, coeff)


def solve_forward_for_u_warped_power_sine_legacy(
    mu: torch.Tensor,
    nu: torch.Tensor,
    omega: torch.Tensor,
    kappa: torch.Tensor,
    N_t: int,
    N_x: int,
    M1: int,
    M2: int,
    t_grid: torch.Tensor,
    x_grid: torch.Tensor,
    *,
    detach_quadrature: bool = False,
) -> torch.Tensor:
    basis_b = mu + nu
    from .operators import get_system_matrix_parametric

    A = get_system_matrix_parametric(
        b=basis_b,
        lamda=mu,
        mu=mu,
        N_t=N_t,
        N_x=N_x,
        M1=M1,
        M2=M2,
        detach_quadrature=detach_quadrature,
    )
    F = build_rhs_warped_power_sine_legacy(
        mu,
        nu,
        omega,
        kappa,
        N_t,
        N_x,
        M1,
        M2,
        detach_quadrature=detach_quadrature,
    ).reshape(mu.shape[0], -1)
    coeff = torch.linalg.solve(A, F).reshape(mu.shape[0], N_t + 1, N_x - 1)
    rho = rho_caller(basis_b, mu, N_t, t_grid)
    psi = phi_caller("DD", torch.ones_like(mu), N_x, x_grid)
    return torch.einsum("bik,bjl,bij->bkl", rho, psi, coeff)
