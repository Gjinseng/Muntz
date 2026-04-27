from typing import Tuple

import torch

from .constants import DEVICE, DTYPE
from .quadrature import torch_gauss_jacobi
from .temporal_basis import j_caller, j_prime_caller


def build_S(
    b: torch.Tensor,
    lamda: torch.Tensor,
    mu: torch.Tensor,
    N: int,
    M1: int,
    M2: int,
    *,
    detach_quadrature: bool = False,
) -> torch.Tensor:
    B = mu.shape[0]
    y_k, w_bk = torch_gauss_jacobi(torch.zeros_like(mu), (1 + 2 * b - mu) / lamda - 1, M1, detach=detach_quadrature)
    x_l, w_bl = torch_gauss_jacobi(-mu, b / lamda - 1, M2, detach=detach_quadrature)

    const_b = b / (lamda**2 * 2 ** ((3 * b - mu + 1) / lamda)) * torch.exp(-torch.lgamma(1 - mu))
    J_bik = j_caller(b, lamda, N, y_k)
    xy = torch.einsum("bl,bk->bkl", (x_l + 1) / 2, y_k + 1) - 1
    J_bjkl = j_caller(b, lamda, N, xy.reshape(B, M1 * M2)).reshape(B, N + 1, M1, M2)

    numer = 1 - x_l
    denom = 1 - ((1 + x_l) / 2) ** (1 / lamda).unsqueeze(-1)
    corr = (numer / denom) ** mu.unsqueeze(-1)
    S1 = torch.einsum("b,bik,bl,bjkl,bk,bl->bij", const_b, J_bik, corr, J_bjkl, w_bk, w_bl)

    y_k, w_bk = torch_gauss_jacobi(torch.zeros_like(mu), (1 + 2 * b - mu) / lamda, M1, detach=detach_quadrature)
    x_l, w_bl = torch_gauss_jacobi(-mu, b / lamda, M2, detach=detach_quadrature)
    const_b = 1 / (2 * lamda * 2 ** ((3 * b - mu + 1) / lamda)) * torch.exp(-torch.lgamma(1 - mu))
    J_bik = j_caller(b, lamda, N, y_k)
    xy = torch.einsum("bl,bk->bkl", (x_l + 1) / 2, y_k + 1) - 1
    Jp_bjkl = j_prime_caller(b, lamda, N, xy.reshape(B, M1 * M2)).reshape(B, N + 1, M1, M2)
    numer = 1 - x_l
    denom = 1 - ((1 + x_l) / 2) ** (1 / lamda).unsqueeze(-1)
    corr = (numer / denom) ** mu.unsqueeze(-1)
    S2 = torch.einsum("b,bik,bl,bjkl,bk,bl->bij", const_b, J_bik, corr, Jp_bjkl, w_bk, w_bl)
    return S1 + S2


def build_M(
    b: torch.Tensor,
    lamda: torch.Tensor,
    N: int,
    M: int,
    *,
    detach_quadrature: bool = False,
) -> torch.Tensor:
    y_bk, w_bk = torch_gauss_jacobi(torch.zeros_like(b), (2 * b + 1) / lamda - 1, M, detach=detach_quadrature)
    J = j_caller(b, lamda, N, y_bk)
    const_b = 1 / (lamda * 2 ** ((2 * b + 1) / lamda))
    return torch.einsum("b,bik,bjk,bk->bij", const_b, J, J, w_bk)


def build_legendre_matrix(N_x: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    v = torch.arange(N_x - 1, device=DEVICE, dtype=DTYPE)
    D_mass = 2 / (2 * v + 1) + 2 / (2 * v + 5)
    U_mass = -2 / (2 * v[:-2] + 5)
    M_legendre = torch.diag(D_mass) + torch.diag(U_mass, diagonal=2) + torch.diag(U_mass, diagonal=-2)
    D_stiff = 4 * v + 6
    S_legendre = torch.diag(D_stiff)
    mix = 2 * torch.diag(torch.ones(N_x - 2, dtype=DTYPE, device=DEVICE), diagonal=1) - 2 * torch.diag(
        torch.ones(N_x - 2, dtype=DTYPE, device=DEVICE), diagonal=-1
    )
    return M_legendre, S_legendre, mix


def kron_along_batch(S_t: torch.Tensor, M_x: torch.Tensor) -> torch.Tensor:
    B, Nt, _ = S_t.shape
    _, Nx, _ = M_x.shape
    K = torch.einsum("bij,bkl->bikjl", S_t, M_x)
    return K.reshape(B, Nt * Nx, Nt * Nx)


def get_system_matrix(
    mu: torch.Tensor,
    N_t: int,
    N_x: int,
    M1: int,
    M2: int,
    *,
    detach_quadrature: bool = False,
) -> torch.Tensor:
    b = mu
    lamda = mu
    return get_system_matrix_parametric(
        b=b,
        lamda=lamda,
        mu=mu,
        N_t=N_t,
        N_x=N_x,
        M1=M1,
        M2=M2,
        detach_quadrature=detach_quadrature,
    )


def get_system_matrix_parametric(
    b: torch.Tensor,
    lamda: torch.Tensor,
    mu: torch.Tensor,
    N_t: int,
    N_x: int,
    M1: int,
    M2: int,
    *,
    detach_quadrature: bool = False,
) -> torch.Tensor:
    S_t = build_S(b, lamda, mu, N_t, M1, M2, detach_quadrature=detach_quadrature)
    M_t = build_M(b, lamda, N_t, M1, detach_quadrature=detach_quadrature)
    M_x, S_x, Mix_x = build_legendre_matrix(N_x)
    M_x_b = M_x.unsqueeze(0).expand(mu.shape[0], -1, -1)
    S_x_b = S_x.unsqueeze(0).expand(mu.shape[0], -1, -1)
    Mix_x_b = Mix_x.unsqueeze(0).expand(mu.shape[0], -1, -1)
    return kron_along_batch(S_t, M_x_b) + kron_along_batch(M_t, S_x_b) + kron_along_batch(M_t, Mix_x_b)
