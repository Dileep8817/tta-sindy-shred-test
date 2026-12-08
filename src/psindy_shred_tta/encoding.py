# Sensor windowing and frozen-encoder latent extraction.

import numpy as np
import torch

def make_windows(x: np.ndarray, model, lags: int, sensor_locations: np.ndarray):
    xs = model._scaler.transform(x)
    n = xs.shape[0] - int(lags)
    windows = np.stack([xs[i:i + lags, sensor_locations] for i in range(n)])
    device = next(model._shred.parameters()).device
    windows = torch.tensor(windows, dtype=torch.float32).to(device)
    return windows, x[lags - 1:lags - 1 + n]

def encode(model, windows: torch.Tensor) -> torch.Tensor:
    model._shred.eval()
    device = next(model._shred.parameters()).device
    windows = windows.to(device)
    with torch.no_grad():
        z = model._shred.gru_outputs(windows, sindy=False).clone()
        lo = model._latent_train_min.to(z.device)
        hi = model._latent_train_max.to(z.device)
        z = 2.0 * (z - lo) / (hi - lo) - 1.0
    return z.detach().cpu().to(torch.float64)

def encode_regime(model, x: np.ndarray, lags: int, sensor_locations: np.ndarray):
    windows, x_target = make_windows(x, model, lags, sensor_locations)
    z = encode(model, windows)
    x_scaled = torch.tensor(model._scaler.transform(x_target), dtype=torch.float64)
    return z, x_target, x_scaled