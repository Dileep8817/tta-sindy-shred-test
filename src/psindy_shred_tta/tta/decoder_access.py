
# Access to the frozen SHRED decoder's output layer and hidden features.

from typing import Tuple

import torch

from .sindy_core import sindy_library 

def output_layer(model) -> Tuple[torch.Tensor, torch.Tensor]:
    layer = model._shred.linear3
    return (layer.weight.detach().cpu().to(torch.float64),
            layer.bias.detach().cpu().to(torch.float64))

def decoder_features(model, z: torch.Tensor) -> torch.Tensor:
    net = model._shred
    net.eval()
    device = next(net.parameters()).device
    zt = torch.as_tensor(z, dtype=torch.float32).to(device)
    lo = model._latent_train_min.to(zt.device)
    hi = model._latent_train_max.to(zt.device)
    zt = (zt + 1.0) / 2.0 * (hi - lo) + lo
    with torch.no_grad():
        h = torch.nn.functional.relu(net.linear1(zt))
        h = torch.nn.functional.relu(net.linear2(h))
    return h.detach().cpu().to(torch.float64)

def decode_full(phi: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return phi @ w.T + b

def decode_sensors(phi: torch.Tensor, w: torch.Tensor, b: torch.Tensor,
                   sensor_idx: torch.Tensor) -> torch.Tensor:
    idx = sensor_idx.to(torch.long)
    return phi @ w.index_select(0, idx).T + b.index_select(0, idx)

def pooled_xi(model) -> torch.Tensor:
    e = model._shred.e_sindy
    with torch.no_grad():
        xi = (e.coefficients * e.coefficient_mask).detach().cpu()
    xi = xi.mean(dim=0).to(torch.float64)
    lo = model._latent_train_min.detach().cpu().to(torch.float64)
    hi = model._latent_train_max.detach().cpu().to(torch.float64)
    a, b = (hi - lo) / 2.0, (hi + lo) / 2.0
    p = int(model._poly_order)
    g = torch.Generator().manual_seed(0)
    Zs = torch.rand(512, a.numel(), generator=g, dtype=torch.float64) * 2 - 1
    M = torch.linalg.lstsq(sindy_library(Zs, p), sindy_library(a * Zs + b, p)).solution
    return (M @ xi) / a