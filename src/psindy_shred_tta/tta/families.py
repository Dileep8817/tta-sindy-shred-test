
# Source-fit parametric families: the context coordinate, Xi(c), DeltaW(c).

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
import torch

from .decoder_access import output_layer
from .sindy_core import finite_difference, sindy_library

@dataclass(frozen=True)
class ContextCoordinate:
    mu_bar: float
    sigma_mu: float
    sigma_c: float

    def to_c(self, mu) -> np.ndarray:
        return (np.asarray(mu, dtype=float) - self.mu_bar) / self.sigma_mu

    def to_mu(self, c) -> np.ndarray:
        return np.asarray(c, dtype=float) * self.sigma_mu + self.mu_bar

def context_coordinate(source_mus: Sequence[float]) -> ContextCoordinate:
    mus = np.asarray(source_mus, dtype=float)
    if mus.size < 2:
        raise ValueError("at least two source regimes are required")
    mu_bar = float(mus.mean())
    sigma_mu = float(mus.std(ddof=1))
    if sigma_mu <= 0.0:
        raise ValueError("source regimes must have nonzero spread")
    c = (mus - mu_bar) / sigma_mu
    return ContextCoordinate(mu_bar, sigma_mu, float(c.std(ddof=1)))

def fit_dynamics_family(z_by_regime: Sequence[torch.Tensor], c_source: Sequence[float],
                        dt: float, poly_order: int, ridge_xi0: float,
                        ridge_xi1: float) -> Tuple[torch.Tensor, torch.Tensor]:
    gram = rhs = None
    n_rows = 0
    for z, c in zip(z_by_regime, c_source):
        z_left, zdot = finite_difference(torch.as_tensor(z).cpu(), dt)
        theta = sindy_library(z_left, poly_order)
        design = torch.cat([theta, float(c) * theta], dim=1)
        if gram is None:
            p = design.shape[1]
            gram = torch.zeros(p, p, dtype=torch.float64)
            rhs = torch.zeros(p, zdot.shape[1], dtype=torch.float64)
        gram += design.T @ design
        rhs += design.T @ zdot
        n_rows += design.shape[0]

    half = gram.shape[0] // 2
    penalty = torch.cat([
        float(ridge_xi0) * torch.ones(half, dtype=torch.float64),
        float(ridge_xi1) * torch.ones(half, dtype=torch.float64)])
    sol = torch.linalg.solve(gram + n_rows * torch.diag(penalty), rhs)
    return sol[:half].contiguous(), sol[half:].contiguous()

def xi_of_c(xi0: torch.Tensor, xi1: torch.Tensor, c: float) -> torch.Tensor:
    return xi0 + float(c) * xi1

@dataclass(frozen=True)
class DecoderFamily:
    dw0: torch.Tensor
    dw1: torch.Tensor
    db0: torch.Tensor
    db1: torch.Tensor

    def at(self, c: float) -> Tuple[torch.Tensor, torch.Tensor]:
        c = float(c)
        return self.dw0 + c * self.dw1, self.db0 + c * self.db1

def fit_decoder_family(model, phi_by_regime: Sequence[torch.Tensor],
                       x_by_regime: Sequence[torch.Tensor], c_source: Sequence[float],
                       ridge_dw0: float, ridge_dw1: float) -> DecoderFamily:
    w, b = output_layer(model)
    n_feat = int(phi_by_regime[0].shape[1])
    n_aug = n_feat + 1
    scale = float(torch.as_tensor(phi_by_regime[0]).to(torch.float64).pow(2).mean().sqrt())

    gram = torch.zeros(2 * n_aug, 2 * n_aug, dtype=torch.float64)
    rhs = None
    n_rows = 0
    for phi, x, c in zip(phi_by_regime, x_by_regime, c_source):
        phi = torch.as_tensor(phi).cpu().to(torch.float64)
        x = torch.as_tensor(x).cpu().to(torch.float64)
        ones = scale * torch.ones(phi.shape[0], 1, dtype=torch.float64)
        phi_aug = torch.cat([phi, ones], dim=1)
        design = torch.cat([phi_aug, float(c) * phi_aug], dim=1)
        resid = x - (phi @ w.T + b)
        if rhs is None:
            rhs = torch.zeros(2 * n_aug, resid.shape[1], dtype=torch.float64)
        gram += design.T @ design
        rhs += design.T @ resid
        n_rows += phi.shape[0]

    penalty = torch.cat([
        float(ridge_dw0) * torch.ones(n_aug, dtype=torch.float64),
        float(ridge_dw1) * torch.ones(n_aug, dtype=torch.float64)])
    sol = torch.linalg.solve(gram + n_rows * torch.diag(penalty), rhs)

    e0, e1 = sol[:n_aug].T.contiguous(), sol[n_aug:].T.contiguous()
    return DecoderFamily(
        dw0=e0[:, :n_feat].contiguous(), dw1=e1[:, :n_feat].contiguous(),
        db0=(e0[:, n_feat] * scale).contiguous(),
        db1=(e1[:, n_feat] * scale).contiguous())