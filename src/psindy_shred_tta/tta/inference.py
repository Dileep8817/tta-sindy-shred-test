
# Test-time inference of the two scalar contexts.

from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch

from .decoder_access import decode_sensors, decoder_features, output_layer
from .families import xi_of_c
from .sindy_core import rollout

@dataclass
class LMDiagnostics:
    n_iter: int
    n_accept: int
    n_reject: int
    loss_init: float
    loss_final: float
    stop_reason: str
    grid_c: List[float] = field(default_factory=list)
    grid_loss: List[float] = field(default_factory=list)

@dataclass
class ContextResult:
    c_dyn: float
    c_dec: float
    xi: torch.Tensor
    delta_w: torch.Tensor
    delta_b: torch.Tensor
    z_hat: torch.Tensor
    diag: LMDiagnostics

def _base_layer(model, decoder_family):
    w, b = output_layer(model)
    return w + decoder_family.dw0, b + decoder_family.db0

def _stage1_residual(model, xi0, xi1, z_anchor, y_calib, sensor_idx, dt,
                     poly_order, w_base, b_base):
    steps = int(y_calib.shape[0]) - 1

    def residual(c: float) -> torch.Tensor:
        z = rollout(z_anchor, xi_of_c(xi0, xi1, c), steps, dt, poly_order)
        phi = decoder_features(model, z)
        y_hat = decode_sensors(phi, w_base, b_base, sensor_idx)
        return (y_calib - y_hat).reshape(-1)

    return residual

def infer_dynamics_context(model, xi0, xi1, decoder_family, z_anchor, y_calib,
                           sensor_idx, dt, poly_order, lambda_dyn, sigma_c,
                           c_max, bracket_grid=61, lm_max_iter=50, lm_mu0=1e-3,
                           lm_fd_eps=1e-3):
    prior = float(lambda_dyn) / float(sigma_c) ** 2
    eps = float(lm_fd_eps) * float(sigma_c)
    bound = abs(float(c_max))

    residual = _stage1_residual(
        model, xi0, xi1, z_anchor, y_calib, sensor_idx, dt, poly_order,
        *_base_layer(model, decoder_family))

    def loss_of(c: float) -> float:
        r = residual(c)
        loss = float(r @ r) + prior * c * c
        # a divergent rollout gives NaN; map it to inf so the grid never selects it
        return loss if np.isfinite(loss) else float("inf")

    grid = np.linspace(-bound, bound, int(bracket_grid))
    grid_loss = [loss_of(float(g)) for g in grid]
    c = float(grid[int(np.argmin(grid_loss))])

    loss = loss_init = float(np.min(grid_loss))
    mu = float(lm_mu0)
    n_accept = n_reject = 0
    stop_reason = "max_iter"
    n_iter = 0

    for n_iter in range(1, int(lm_max_iter) + 1):
        r = residual(c)
        jac = (residual(c + eps) - residual(c - eps)) / (2.0 * eps)
        g = float(jac @ r) + prior * c
        h = float(jac @ jac) + prior

        stepped = False
        for _ in range(25):
            step = -g / (h + mu)
            c_try = float(np.clip(c + step, -bound, bound))
            loss_try = loss_of(c_try)
            if loss_try < loss:
                c, loss = c_try, loss_try
                mu = max(mu / 10.0, 1e-12)
                n_accept += 1
                stepped = True
                break
            mu = min(mu * 10.0, 1e10)
            n_reject += 1

        if not stepped:
            stop_reason = "damping_exhausted"
            break
        if abs(step) < 1e-10 * (1.0 + abs(c)):
            stop_reason = "step_tol"
            break

    diag = LMDiagnostics(
        n_iter=n_iter, n_accept=n_accept, n_reject=n_reject,
        loss_init=loss_init, loss_final=loss, stop_reason=stop_reason,
        grid_c=[float(g) for g in grid], grid_loss=[float(v) for v in grid_loss])
    return c, diag

def fit_decoder_context(model, decoder_family, z_hat, y_calib, sensor_idx,
                        lambda_dec, sigma_c):
    w_base, b_base = _base_layer(model, decoder_family)
    idx = sensor_idx.to(torch.long)
    phi = decoder_features(model, z_hat)

    y_base = decode_sensors(phi, w_base, b_base, idx)
    a = (phi @ decoder_family.dw1.index_select(0, idx).T
         + decoder_family.db1.index_select(0, idx)).reshape(-1)
    y_tilde = (y_calib - y_base).reshape(-1)

    denom = float(a @ a) + float(lambda_dec) / float(sigma_c) ** 2
    c_dec = float((a @ y_tilde) / denom)
    dw, db = decoder_family.at(c_dec)
    return c_dec, dw, db

def infer_context(model, xi0, xi1, decoder_family, z_anchor, y_calib, sensor_idx,
                  dt, poly_order, lambda_dyn, lambda_dec, sigma_c, c_max,
                  bracket_grid=61, lm_max_iter=50, lm_mu0=1e-3, lm_fd_eps=1e-3):
    c_dyn, diag = infer_dynamics_context(
        model, xi0, xi1, decoder_family, z_anchor, y_calib, sensor_idx, dt,
        poly_order, lambda_dyn, sigma_c, c_max, bracket_grid, lm_max_iter,
        lm_mu0, lm_fd_eps)

    xi = xi_of_c(xi0, xi1, c_dyn)
    z_hat = rollout(z_anchor, xi, int(y_calib.shape[0]) - 1, dt, poly_order)
    c_dec, dw, db = fit_decoder_context(
        model, decoder_family, z_hat, y_calib, sensor_idx, lambda_dec, sigma_c)

    return ContextResult(c_dyn=c_dyn, c_dec=c_dec, xi=xi, delta_w=dw,
                         delta_b=db, z_hat=z_hat, diag=diag)