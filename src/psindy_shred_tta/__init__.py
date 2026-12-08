"""Context-conditioned test-time adaptation for parametric SINDy-SHRED.

Modules:
    config         -- layered YAML loading, validation and hashing
    navier_stokes  -- 2D vorticity solver, data generation and I/O
    sensors        -- sensor placement and measurement noise
    encoding       -- sensor windowing and frozen-encoder latents
    evaluation     -- relative-error metrics
    metrics        -- the frozen metrics.json schema
    plotting       -- shared figure style
    tta            -- the method: families, two-stage inference, arms
"""

from . import (config, encoding, evaluation, metrics, navier_stokes, plotting,
               sensors, tta)

SYSTEMS = {
    "navier_stokes_2d": navier_stokes,
    "kolmogorov_2d": navier_stokes,
}


def get_system(name: str):
    if name not in SYSTEMS:
        raise ValueError(f"unknown system: {name!r}. registered: {sorted(SYSTEMS)}")
    return SYSTEMS[name]


__all__ = ["SYSTEMS", "config", "encoding", "evaluation", "get_system",
           "metrics", "navier_stokes", "plotting", "sensors", "tta"]