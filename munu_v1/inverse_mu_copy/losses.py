from typing import Tuple

import torch

from .constants import DTYPE


def normalized_decay_terms(c_mk: torch.Tensor, beta: float, eps: float = 1e-10) -> Tuple[torch.Tensor, torch.Tensor]:
    abs_c = c_mk.abs()
    K = abs_c.shape[-1]

    mode_norm = torch.linalg.norm(abs_c, dim=-1, keepdim=True).clamp_min(eps)
    c_hat = abs_c / mode_norm

    k = torch.arange(K, dtype=DTYPE, device=c_mk.device)
    w = torch.exp(beta * k)
    w = w / w.sum()
    spectral = torch.einsum("bmk,k->b", c_hat**2, w)

    if K <= 1:
        mono_penalty = torch.zeros_like(spectral)
    else:
        delta = c_hat[..., 1:] - c_hat[..., :-1]
        inc = torch.relu(delta)
        kw = torch.arange(K - 1, dtype=DTYPE, device=c_mk.device)
        rw = torch.exp(beta * kw)
        rw = rw / rw.sum()
        mono_penalty = torch.einsum("bmk,k->b", inc**2, rw)

    return spectral, mono_penalty


def weighted_decay_loss(c_mk: torch.Tensor, beta: float, reg_lambda: float, mu: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    spectral, mono_penalty = normalized_decay_terms(c_mk, beta=beta, eps=eps)
    regularizer = reg_lambda / (mu + eps)
    return spectral + mono_penalty + regularizer

