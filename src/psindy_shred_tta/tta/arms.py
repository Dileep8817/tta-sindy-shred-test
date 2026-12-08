
# The four evaluation arms, deployed from the end of the calibration window.

from typing import Dict

import torch

from .decoder_access import decode_full, decoder_features, output_layer
from .inference import fit_decoder_context
from .sindy_core import rollout, spectral_abscissa

ARMS = ("no_adapt", "decoder_only", "dynamics_only", "full")

def deploy(model, z_anchor, xi, horizon, dt, poly_order, delta_w=None, delta_b=None):
    z_pred = rollout(z_anchor, xi, horizon, dt, poly_order)
    w, b = output_layer(model)
    if delta_w is not None:
        w = w + delta_w.cpu().to(torch.float64)
    if delta_b is not None:
        b = b + delta_b.cpu().to(torch.float64)
    x_pred = decode_full(decoder_features(model, z_pred), w, b)
    return z_pred, x_pred

def run_arms(model, xi_pooled, result, decoder_family, z_calib, y_calib,
             sensor_idx, z_anchor, horizon, dt, poly_order, lambda_dec,
             sigma_c) -> Dict[str, dict]:
    latent_dim = int(z_calib.shape[1])
    z_pool = rollout(z_calib[0], xi_pooled, int(y_calib.shape[0]) - 1, dt, poly_order)
    c_dec_pool, dw_pool, db_pool = fit_decoder_context(
        model, decoder_family, z_pool, y_calib, sensor_idx, lambda_dec, sigma_c)

    spec = {
        "no_adapt": (xi_pooled, None, None),
        "decoder_only": (xi_pooled, dw_pool, db_pool),
        "dynamics_only": (result.xi, None, None),
        "full": (result.xi, result.delta_w, result.delta_b),
    }

    out = {}
    for name, (xi, dw, db) in spec.items():
        z_pred, x_pred = deploy(model, z_anchor, xi, horizon, dt, poly_order, dw, db)
        out[name] = {"z_pred": z_pred, "x_pred": x_pred,
                     "rho_max": spectral_abscissa(xi, latent_dim)}
    out["decoder_only"]["c_dec_pooled"] = c_dec_pool
    return out