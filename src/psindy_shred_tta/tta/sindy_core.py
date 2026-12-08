
# Latent SINDy primitives: library, Euler rollout, spectral diagnostic.

import numpy as np
import torch

def library_size(latent_dim: int, poly_order: int) -> int:
    from scipy.special import binom
    return int(sum(binom(latent_dim + k - 1, k) for k in range(poly_order + 1)))

def sindy_library(z: torch.Tensor, poly_order: int) -> torch.Tensor:
    d = z.shape[1]
    cols = [torch.ones(z.shape[0], dtype=z.dtype, device=z.device)]
    for i in range(d):
        cols.append(z[:, i])
    if poly_order > 1:
        for i in range(d):
            for j in range(i, d):
                cols.append(z[:, i] * z[:, j])
    if poly_order > 2:
        for i in range(d):
            for j in range(i, d):
                for k in range(j, d):
                    cols.append(z[:, i] * z[:, j] * z[:, k])
    if poly_order > 3:
        for i in range(d):
            for j in range(i, d):
                for k in range(j, d):
                    for p in range(k, d):
                        cols.append(z[:, i] * z[:, j] * z[:, k] * z[:, p])
    if poly_order > 4:
        for i in range(d):
            for j in range(i, d):
                for k in range(j, d):
                    for p in range(k, d):
                        for q in range(p, d):
                            cols.append(z[:, i] * z[:, j] * z[:, k] * z[:, p] * z[:, q])
    return torch.stack(cols, dim=1)

def rollout(z0: torch.Tensor, xi: torch.Tensor, steps: int, dt: float,
            poly_order: int) -> torch.Tensor:
    batched = z0.ndim == 2
    z = (z0 if batched else z0.unsqueeze(0)).to(torch.float64)
    xi = xi.to(torch.float64)
    out = torch.empty((steps + 1,) + tuple(z.shape), dtype=torch.float64)
    out[0] = z
    for t in range(steps):
        z = z + dt * (sindy_library(z, poly_order) @ xi)
        out[t + 1] = z
    return out if batched else out[:, 0, :]

def finite_difference(z: torch.Tensor, dt: float):
    z = z.to(torch.float64)
    return z[:-1], (z[1:] - z[:-1]) / dt

def spectral_abscissa(xi: torch.Tensor, latent_dim: int) -> float:
    a = xi[1:latent_dim + 1, :].detach().cpu().numpy().T
    return float(np.max(np.real(np.linalg.eigvals(a))))