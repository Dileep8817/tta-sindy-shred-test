# Sensor placement on a flattened 2D field.

import numpy as np


def place(nx: int, ny: int, num: int, placement: str, seed: int) -> np.ndarray:
    if num > nx * ny:
        raise ValueError(f"num={num} exceeds grid size {nx * ny}")
    if placement == "random":
        idx = np.random.default_rng(seed).choice(nx * ny, size=num, replace=False)
    elif placement == "linspace":
        side = int(np.ceil(np.sqrt(num)))
        ii = np.linspace(0, nx - 1, side, dtype=int)
        jj = np.linspace(0, ny - 1, side, dtype=int)
        idx = np.array([i * ny + j for i in ii for j in jj])[:num]
    else:
        raise ValueError(f"unknown placement: {placement}")
    return np.sort(idx.astype(np.int64))


def add_noise(y: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    if sigma == 0.0:
        return y
    rng = np.random.default_rng(seed)
    return y + rng.normal(0.0, sigma * y.std(axis=0, keepdims=True), size=y.shape)