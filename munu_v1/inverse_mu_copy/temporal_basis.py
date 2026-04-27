import torch

from .constants import DTYPE


def phi_caller(kind: str, alpha: torch.Tensor, N: int, y: torch.Tensor) -> torch.Tensor:
    B = alpha.shape[0]
    if y.dim() == 1:
        y = y.unsqueeze(0)
    M = y.shape[-1]
    alpha = alpha.reshape(B, 1)

    S_list = [torch.ones((B, M), dtype=DTYPE, device=alpha.device)]
    y_ones = torch.ones_like(y, dtype=DTYPE, device=alpha.device)
    S_list.append((1 / alpha + 1) * 0.5 * y + 0.5 * (1 - 1 / alpha) * y_ones)
    beta = 1 / alpha - 1
    for k in range(1, N):
        a = (2 * k + beta + 1) * (2 * k + beta + 2) / (2 * (k + 1) * (k + beta + 1))
        b = beta**2 * (2 * k + beta + 1) / (2 * (k + 1) * (k + beta + 1) * (2 * k + beta))
        c = k * (k + beta) * (2 * k + beta + 2) / ((k + 1) * (k + beta + 1) * (2 * k + beta))
        S_list.append((a * y - b) * S_list[k] - c * S_list[k - 1])
    S = torch.stack(S_list, dim=1)

    if kind == "DD":
        v = torch.arange(N - 1, dtype=DTYPE, device=alpha.device)
        a = (-(1 / alpha - 1) * (2 * v + 1 / alpha + 2) / ((v + 1 / alpha) * (2 * v + 1 / alpha + 3))).reshape(B, -1, 1)
        b = (-(v + 2) * (2 * v + 1 / alpha + 1) / ((v + 1 / alpha) * (2 * v + 1 / alpha + 3))).reshape(B, -1, 1)
        return S[:, : N - 1, :] + a * S[:, 1:N, :] + b * S[:, 2:, :]
    if kind == "DN":
        v = torch.arange(N, dtype=DTYPE, device=alpha.device)
        a = ((v + 1) / (v + 1 / alpha)).reshape(B, -1, 1)
        return S[:, :N, :] + a * S[:, 1:, :]
    return S


def j_caller(b: torch.Tensor, lamda: torch.Tensor, N: int, y: torch.Tensor) -> torch.Tensor:
    B = b.shape[0]
    if y.dim() == 1:
        y = y.unsqueeze(0)
    M = y.shape[-1]
    b = b.reshape(B, 1)
    lamda = lamda.reshape(B, 1)

    beta = (2 * b + 1) / lamda - 1
    S_list = [torch.ones((B, M), dtype=DTYPE, device=b.device)]
    y_ones = torch.ones_like(y)
    S_list.append((0.5 * beta + 1) * y - beta * 0.5 * y_ones)
    for k in range(1, N):
        a = (2 * k + beta + 1) * (2 * k + beta + 2) / (2 * (k + 1) * (k + beta + 1))
        bb = beta**2 * (2 * k + beta + 1) / (2 * (k + 1) * (k + beta + 1) * (2 * k + beta))
        c = k * (k + beta) * (2 * k + beta + 2) / ((k + 1) * (k + beta + 1) * (2 * k + beta))
        S_list.append((a * y - bb) * S_list[k] - c * S_list[k - 1])
    return torch.stack(S_list, dim=1)


def j_prime_caller(b: torch.Tensor, lamda: torch.Tensor, N: int, y: torch.Tensor) -> torch.Tensor:
    B = b.shape[0]
    if y.dim() == 1:
        y = y.unsqueeze(0)
    M = y.shape[-1]
    b = b.reshape(B, 1)
    lamda = lamda.reshape(B, 1)
    beta = (2 * b + 1) / lamda

    D_list = [
        torch.zeros((B, M), dtype=DTYPE, device=b.device),
        torch.ones((B, M), dtype=DTYPE, device=b.device),
    ]
    for k in range(N - 1):
        a = (2 * k + 1 + beta + 1) * (2 * k + 1 + beta + 2) / (2 * (k + 1) * (k + 1 + beta + 1))
        bb = (beta**2 - 1) * (2 * k + 1 + beta + 1) / (2 * (k + 1) * (k + 1 + beta + 1) * (2 * k + 1 + beta))
        c = (k + 1) * (k + beta) * (2 * k + 1 + beta + 2) / ((k + 1) * (k + 1 + beta + 1) * (2 * k + 1 + beta))
        D_list.append((a * y - bb) * D_list[k + 1] - c * D_list[k])
    D = torch.stack(D_list, dim=1)
    v = torch.arange(N + 1, dtype=DTYPE, device=b.device).unsqueeze(0)
    return torch.einsum("bi,bij->bij", 0.5 * (v + beta), D)


def rho_caller(b: torch.Tensor, lamda: torch.Tensor, N: int, t: torch.Tensor) -> torch.Tensor:
    if t.dim() == 1:
        t = t.unsqueeze(0)
    y = 2 * t ** lamda.unsqueeze(-1) - 1
    J = j_caller(b, lamda, N, y)
    return torch.einsum("bk,bik->bik", t ** b.unsqueeze(-1), J)


def phi_prime_caller(kind: str, alpha: torch.Tensor, N: int, y: torch.Tensor) -> torch.Tensor:
    """
    Analytic first derivative d/dy of phi_caller(kind, alpha, N, y).
    """
    B = alpha.shape[0]
    if y.dim() == 1:
        y = y.unsqueeze(0)
    M = y.shape[-1]
    alpha = alpha.reshape(B, 1)
    y = y.to(dtype=DTYPE, device=alpha.device)

    d_list = [
        torch.zeros((B, M), dtype=DTYPE, device=alpha.device),
        torch.ones((B, M), dtype=DTYPE, device=alpha.device),
    ]

    beta = 1 / alpha
    for k in range(N - 1):
        a = (2 * k + beta + 2) * (2 * k + beta + 3) / (2 * (k + 1) * (k + beta + 2))
        b = (beta**2 - 1) * (2 * k + beta + 2) / (2 * (k + 1) * (k + beta + 2) * (2 * k + beta + 1))
        c = (k + beta) * (2 * k + beta + 3) / ((k + beta + 2) * (2 * k + beta + 1))
        d_k_plus_2 = (a * y - b) * d_list[k + 1] - c * d_list[k]
        d_list.append(d_k_plus_2)
    d = torch.stack(d_list, dim=1)

    if kind == "DD":
        v = torch.arange(N - 1, dtype=DTYPE, device=alpha.device)
        a = (0.5 * (v + 1 / alpha)).reshape(B, -1, 1)
        b = (
            -0.5
            * (v + 1 / alpha + 1)
            * (1 / alpha - 1)
            * (2 * v + 1 / alpha + 2)
            / ((v + 1 / alpha) * (2 * v + 1 / alpha + 3))
        ).reshape(B, -1, 1)
        c = (
            -0.5
            * (v + 1 / alpha + 2)
            * ((v + 2) * (2 * v + 1 / alpha + 1))
            / ((v + 1 / alpha) * (2 * v + 1 / alpha + 3))
        ).reshape(B, -1, 1)
        return a * d[:, : N - 1, :] + b * d[:, 1:N, :] + c * d[:, 2:, :]

    if kind == "DN":
        v = torch.arange(N, dtype=DTYPE, device=alpha.device)
        a = (0.5 * (v + 1 / alpha)).reshape(B, -1, 1)
        b = (0.5 * (v + 1 / alpha + 1) * (v + 1) / (v + 1 / alpha)).reshape(B, -1, 1)
        return a * d[:, :N, :] + b * d[:, 1:, :]

    return d


def phi_double_prime_caller(kind: str, alpha: torch.Tensor, N: int, y: torch.Tensor) -> torch.Tensor:
    """
    Analytic second derivative d^2/dy^2 of phi_caller(kind, alpha, N, y).
    """
    B = alpha.shape[0]
    if y.dim() == 1:
        y = y.unsqueeze(0)
    M = y.shape[-1]
    alpha = alpha.reshape(B, 1)
    y = y.to(dtype=DTYPE, device=alpha.device)

    beta = 1 / alpha + 1
    dd_list = [
        torch.zeros((B, M), dtype=DTYPE, device=alpha.device),
        torch.zeros((B, M), dtype=DTYPE, device=alpha.device),
        torch.ones((B, M), dtype=DTYPE, device=alpha.device),
    ]

    for k in range(N - 2):
        a = (2 * k + beta + 3) * (2 * k + beta + 4) / (2 * (k + 1) * (k + beta + 3))
        b = (beta**2 - 4) * (2 * k + beta + 3) / (2 * (k + 1) * (k + beta + 3) * (2 * k + beta + 2))
        c = (k + 2) * (k + beta) * (2 * k + beta + 4) / ((k + 1) * (k + beta + 3) * (2 * k + beta + 2))
        dd_k_plus_1 = (a * y - b) * dd_list[k + 2] - c * dd_list[k + 1]
        dd_list.append(dd_k_plus_1)
    dd = torch.stack(dd_list, dim=1)

    if kind == "DD":
        v = torch.arange(N - 1, dtype=DTYPE, device=alpha.device)
        a = (0.25 * (v + 1 / alpha) * (v + 1 / alpha + 1)).reshape(B, -1, 1)
        b = (
            -0.25
            * (v + 1 / alpha + 1)
            * (v + 1 / alpha + 2)
            * (1 / alpha - 1)
            * (2 * v + 1 / alpha + 2)
            / ((v + 1 / alpha) * (2 * v + 1 / alpha + 3))
        ).reshape(B, -1, 1)
        c = (
            -0.25
            * (v + 1 / alpha + 2)
            * (v + 1 / alpha + 3)
            * ((v + 2) * (2 * v + 1 / alpha + 1))
            / ((v + 1 / alpha) * (2 * v + 1 / alpha + 3))
        ).reshape(B, -1, 1)
        return a * dd[:, : N - 1, :] + b * dd[:, 1:N, :] + c * dd[:, 2:, :]

    if kind == "DN":
        v = torch.arange(N, dtype=DTYPE, device=alpha.device)
        a = (0.25 * (v + 1 / alpha) * (v + 1 / alpha + 1)).reshape(B, -1, 1)
        b = (0.25 * (v + 1 / alpha + 1) * (v + 1 / alpha + 2) * (v + 1) / (v + 1 / alpha)).reshape(B, -1, 1)
        return a * dd[:, :N, :] + b * dd[:, 1:, :]

    return dd


def Derivative_Phi_Caller(kind: str, alpha: torch.Tensor, N: int, y: torch.Tensor) -> torch.Tensor:
    return phi_prime_caller(kind, alpha, N, y)


def Double_Prime_Phi_Caller(kind: str, alpha: torch.Tensor, N: int, y: torch.Tensor) -> torch.Tensor:
    return phi_double_prime_caller(kind, alpha, N, y)
