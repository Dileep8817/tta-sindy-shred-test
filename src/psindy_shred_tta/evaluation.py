
# Error metrics

import numpy as np

def relative_error(pred, true) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    denom = np.linalg.norm(true)
    if denom == 0.0:
        return float("nan")
    return float(np.linalg.norm(pred - true) / denom)

def improvement_percent(baseline: float, adapted: float) -> float:
    if baseline == 0.0:
        return float("nan")
    return 100.0 * (baseline - adapted) / baseline

def channel_errors(pred, true, n_channels: int) -> dict:
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    npix = pred.shape[1] // n_channels
    return {c: relative_error(pred[:, c * npix:(c + 1) * npix],
                              true[:, c * npix:(c + 1) * npix])
            for c in range(n_channels)}