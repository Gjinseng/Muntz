from typing import Tuple

import torch

from .constants import DEVICE, DTYPE


def torch_gauss_jacobi(
    alpha: torch.Tensor,
    beta: torch.Tensor,
    n: int,
    *,
    detach: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    alpha = torch.as_tensor(alpha, dtype=DTYPE, device=DEVICE).reshape(-1, 1)
    beta = torch.as_tensor(beta, dtype=DTYPE, device=DEVICE).reshape(-1, 1)
    if n <= 0:
        return torch.empty(0, dtype=DTYPE, device=DEVICE), torch.empty(0, dtype=DTYPE, device=DEVICE)

    k = torch.arange(n, dtype=DTYPE, device=DEVICE).reshape(1, -1)
    apb = alpha + beta
    denom = (2 * k + apb) * (2 * k + apb + 2)
    a = (beta**2 - alpha**2) / denom

    # Avoid in-place writes on graph-tracked tensors: this branch is hit for
    # the Legendre case alpha + beta == 0 and otherwise silently corrupts grads.
    a_first = torch.where(apb == 0, torch.zeros_like(a[:, :1]), a[:, :1])
    if int(a.shape[1]) > 1:
        a = torch.cat((a_first, a[:, 1:]), dim=1)
    else:
        a = a_first

    t = k[..., :-1]
    kp1 = t + 1.0
    den_sqrt = (2 * t + apb + 1.0) * (2 * t + apb + 3.0)
    num_sqrt = kp1 * (kp1 + alpha) * (kp1 + beta) * (kp1 + apb)
    b = (2.0 / (2 * t + apb + 2.0)) * torch.sqrt(num_sqrt / (den_sqrt + 1e-16))

    A = torch.diag_embed(a) + torch.diag_embed(b, offset=1) + torch.diag_embed(b, offset=-1)
    nodes, vecs = torch.linalg.eigh(A)

    mu0 = 2.0 ** (apb + 1.0) * torch.exp(torch.lgamma(alpha + 1.0) + torch.lgamma(beta + 1.0) - torch.lgamma(apb + 2.0))
    weights = mu0 * (vecs[..., 0, :] ** 2)
    if bool(detach):
        nodes = nodes.detach()
        weights = weights.detach()
    return nodes, weights
