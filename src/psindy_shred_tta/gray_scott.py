"""Gray-Scott reaction-diffusion data generation for parametric SINDy-SHRED TTA.

    u_t = D_u lap(u) - u v^2 + F (1 - u)
    v_t = D_v lap(v) + u v^2 - (F + k) v

on a doubly-periodic square. The adaptation parameter is mu = (F, k). One module
serves both notebooks:

    gray_scott_singleparam.ipynb   one coordinate swept, the other held fixed
    gray_scott_multiparam.ipynb    both coordinates swept on a grid

Interface contract
------------------
Deliberately mirrors ``psindy_shred_tta.burgers`` so the notebook bodies match
the Burgers LM context-adaptation notebook cell for cell:

    data_by_regime, regimes_array, grid, time, dt = \\
        gray_scott.generate_parametric_gray_scott_dataset(regimes=..., ...)
    gray_scott.save_gray_scott_dataset(path=..., data_by_regime=..., regimes=...,
                                       grid=..., time=..., dt=...)
    data_by_regime, regimes_array, grid, time, dt = \\
        gray_scott.load_gray_scott_dataset(path)

``data_by_regime`` has shape (R, T, n_state) with n_state = C * ny * nx, already
flattened, so ``np.concatenate(source_trajectories, axis=0)`` feeds
``SINDySHRED.fit`` unchanged. ``regimes_array`` has shape (R, 2) with columns
(F, k) in **both** notebooks; the single-parameter case is the degenerate one
where a column is constant. Keeping the shape fixed is what lets one module and
one set of helpers serve both.

Flattening is channel-major:

    X[t] = concat_c( field[t, :, :, c].ravel() )

so channel c occupies flat indices [c*ny*nx, (c+1)*ny*nx). ``reshape_state``
inverts this for field plots.

Time units
----------
The raw snapshot spacing is ``dt_sim * save_every``, which is O(10) in grid
units. SINDy-SHRED's ``threshold`` is an *absolute* magnitude threshold on Xi,
tuned in the Burgers notebook at dt = 0.01. Handing it dt = 20 makes zdot three
orders of magnitude smaller and the threshold silently zeroes the whole
coefficient matrix, with no error raised. The trajectory is therefore reported
in rescaled time with spacing ``dt_out`` (default 0.01, matching Burgers). This
is a change of units only: Xi scales inversely and nothing physical moves. The
factor is recorded as ``time_rescale`` in the dataset metadata.

Two regime-selection hazards, instrumented
------------------------------------------
1. **Bifurcation crossing.** mu -> Xi is discontinuous across the boundaries of
   the Pearson phase diagram, which breaks the smooth low-rank family assumption
   behind PCA context conditioning. Use ``scan_parameter_plane`` and require
   ``dominant_wavenumber`` to be constant along the intended sweep.
2. **Stationary patterns.** Much of the (F, k) plane relaxes to a fixed point.
   On such a window every method scores near zero rollout error including the
   pooled baseline, and improvement percentages are noise. ``summarize_regime``
   reports ``stationarity``; ``MIN_STATIONARITY`` is the rejection floor.

Example, single parameter
-------------------------
>>> import psindy_shred_tta.gray_scott as gs
>>> regimes = gs.single_param_sweep("k", [0.0560, 0.0570, 0.0580, 0.0590,
...                                       0.0600, 0.0610, 0.0620], F=0.030)
>>> data, regimes_array, grid, time, dt = \\
...     gs.generate_parametric_gray_scott_dataset(regimes=regimes)

Example, two parameters
-----------------------
>>> regimes = gs.grid_sweep(F_values=[0.026, 0.030, 0.034],
...                         k_values=[0.0575, 0.0595, 0.0615])
>>> data, regimes_array, grid, time, dt = \\
...     gs.generate_parametric_gray_scott_dataset(regimes=regimes)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

__all__ = [
    "GrayScottSimConfig",
    "PRESETS",
    "MIN_STATIONARITY",
    "PARAM_NAMES",
    # sweep construction
    "single_param_sweep",
    "grid_sweep",
    "varying_parameters",
    # burgers-compatible dataset interface
    "generate_parametric_gray_scott_dataset",
    "save_gray_scott_dataset",
    "load_gray_scott_dataset",
    # regime addressing (used by the notebook's §3 helpers)
    "find_regime_index",
    "get_regime",
    "regime_label",
    "regime_token",
    # state / sensor utilities
    "make_grid",
    "reshape_state",
    "flatten_field",
    "sensor_locations_2d",
    "channel_scale_report",
    # family diagnostics (§10) and parameter recovery
    "parameter_features",
    "fit_context_parameter_map",
    "invert_context_parameter",
    # regime screening
    "simulate_gray_scott",
    "make_initial_condition",
    "summarize_regime",
    "scan_parameter_plane",
    "report_regimes",
]


PARAM_NAMES = ("F", "k")
DIFFUSION_PARAM_NAMES = ("du", "dv")
ALL_PARAM_NAMES = PARAM_NAMES + DIFFUSION_PARAM_NAMES

#: Windows whose mean relative per-step change falls below this are effectively
#: stationary; rollout metrics computed on them are uninformative.
MIN_STATIONARITY = 1e-4

#: Convenience (F, k) values in common use. The pattern class also depends on
#: the initial condition and the diffusion ratio, so verify with
#: ``scan_parameter_plane`` rather than trusting the labels.
PRESETS: dict[str, tuple[float, float]] = {
    "solitons": (0.030, 0.062),
    "spots": (0.035, 0.065),
    "mitosis": (0.0367, 0.0649),
    "worms": (0.054, 0.063),
    "labyrinth": (0.026, 0.055),
    "waves": (0.014, 0.054),
    "chaos": (0.026, 0.051),
}


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

@dataclass
class GrayScottSimConfig:
    """Simulation configuration.

    Units are grid units: dx = 1, dt_sim = 1, D_u = 0.16, D_v = 0.08. The ratio
    D_v / D_u = 0.5 matches Pearson's physical values (2e-5, 1e-5), so the
    (F, k) phase classification carries over; only the pattern wavelength
    relative to the domain differs.

    Attributes
    ----------
    nx, ny
        Simulation grid. 128 resolves the Turing wavelength at these
        diffusivities; 64 is for scoping runs only.
    n_burn
        Steps discarded before recording. Set to 0 or a small value to capture
        the pattern-formation transient, which carries richer latent dynamics
        than a converged pattern.
    n_snapshots, save_every
        Recording length and spacing.
    output_downsample
        Stride applied to recorded fields. Simulate fine, store coarse: the
        decoder output dimension is n_channels * ny_out * nx_out, so this is
        the main lever on training cost. 2 gives 64x64x2 = 8192 at nx = 128.
    dt_out
        Reported snapshot spacing after time rescaling. See module docstring.
    ic_seed
        Shared across every regime by construction. Do not vary per regime: if
        the initial condition co-varies with mu, context inference fits initial
        condition differences as well as parameter differences and (F, k)
        recovery is unidentifiable.
    """

    nx: int = 128
    ny: int = 128
    dx: float = 1.0
    dt_sim: float = 1.0
    du: float = 0.16
    dv: float = 0.08

    n_burn: int = 1500
    n_snapshots: int = 800
    save_every: int = 20

    output_downsample: int = 2
    channels: tuple[str, ...] = ("u", "v")

    dt_out: float = 0.01

    ic_kind: str = "center_square"
    ic_seed: int = 0
    ic_patch_frac: float = 0.20
    ic_noise: float = 0.02
    ic_n_blobs: int = 6
    ic_blob_frac: float = 0.06

    n_reaction_substeps: int = 1
    dtype: str = "float32"

    @property
    def nx_out(self) -> int:
        return self.nx // self.output_downsample

    @property
    def ny_out(self) -> int:
        return self.ny // self.output_downsample

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    @property
    def n_state(self) -> int:
        return self.n_channels * self.ny_out * self.nx_out

    @property
    def dt_raw(self) -> float:
        """Physical snapshot spacing in grid time units, before rescaling."""
        return self.dt_sim * self.save_every

    @property
    def time_rescale(self) -> float:
        """Factor mapping raw snapshot spacing onto ``dt_out``."""
        return self.dt_out / self.dt_raw

    @property
    def total_steps(self) -> int:
        return self.n_burn + self.n_snapshots * self.save_every

    def validate(self) -> None:
        if self.nx % self.output_downsample or self.ny % self.output_downsample:
            raise ValueError("output_downsample must divide both nx and ny")
        if self.ic_kind not in ("center_square", "random_blobs"):
            raise ValueError(f"unknown ic_kind {self.ic_kind!r}")
        for c in self.channels:
            if c not in ("u", "v"):
                raise ValueError(f"unknown channel {c!r}")
        if self.du * self.dt_sim / self.dx**2 > 4.0:
            raise ValueError(
                "du * dt_sim / dx^2 is large; the exact propagator damps all "
                "resolvable modes within one step. Reduce dt_sim or refine dx."
            )


# --------------------------------------------------------------------------- #
# Sweep construction
# --------------------------------------------------------------------------- #

def single_param_sweep(
    vary: str,
    values: Iterable[float],
    *,
    F: float | None = None,
    k: float | None = None,
) -> list[tuple[float, float]]:
    """Build a one-dimensional sweep, holding the other coordinate fixed.

    >>> single_param_sweep("k", [0.057, 0.059], F=0.030)
    [(0.03, 0.057), (0.03, 0.059)]
    """
    if vary not in PARAM_NAMES:
        raise ValueError(f"vary must be one of {PARAM_NAMES}, got {vary!r}")
    if vary == "k":
        if F is None:
            raise ValueError("sweeping k requires a fixed F")
        return [(float(F), float(v)) for v in values]
    if k is None:
        raise ValueError("sweeping F requires a fixed k")
    return [(float(v), float(k)) for v in values]


def grid_sweep(
    F_values: Iterable[float],
    k_values: Iterable[float],
) -> list[tuple[float, float]]:
    """Build the full tensor grid of (F, k) pairs, F-major."""
    return [(float(F), float(k)) for F in F_values for k in k_values]


def varying_parameters(regimes_array: np.ndarray, tol: float = 1e-12) -> list[str]:
    """Names of the coordinates that actually vary across a regime list.

    The single-parameter notebook uses this to pick its sweep axis; the
    multi-parameter notebook uses it to assert that both coordinates move.
    """
    arr = np.atleast_2d(np.asarray(regimes_array, dtype=float))
    return [
        name for j, name in enumerate(PARAM_NAMES)
        if float(arr[:, j].max() - arr[:, j].min()) > tol
    ]


# --------------------------------------------------------------------------- #
# Regime addressing (mirrors the notebook's §3 helpers)
# --------------------------------------------------------------------------- #

def _as_pair(mu, parameter_name: str | None = None,
             F: float | None = None, k: float | None = None) -> np.ndarray:
    """Coerce ``mu`` to an (F, k) pair.

    A scalar is interpreted as the value of ``parameter_name`` with the other
    coordinate frozen at ``F`` or ``k``, which is the single-parameter sweep
    convention. A length-2 input is passed through.
    """
    a = np.atleast_1d(np.asarray(mu, dtype=float)).ravel()
    if a.size == 2:
        return a
    if a.size == 1:
        if parameter_name == "k":
            if F is None:
                raise ValueError("a scalar k sweep needs the frozen F")
            return np.array([float(F), float(a[0])])
        if parameter_name == "F":
            if k is None:
                raise ValueError("a scalar F sweep needs the frozen k")
            return np.array([float(a[0]), float(k)])
        raise ValueError(
            f"scalar regime {mu!r} needs parameter_name in {PARAM_NAMES} "
            "plus the frozen value of the other coordinate"
        )
    raise ValueError(f"regime must be a scalar or an (F, k) pair, got {mu!r}")


def regimes_to_pairs(regimes, parameter_name: str | None = None,
                     F: float | None = None, k: float | None = None) -> np.ndarray:
    """(R,) scalars or (R, 2) pairs -> (R, 2) pairs."""
    arr = np.asarray(regimes, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr
    arr = np.atleast_1d(arr).ravel()
    return np.array([_as_pair(v, parameter_name, F, k) for v in arr], dtype=float)


def find_regime_index(regimes_array: np.ndarray, mu, rtol: float = 1e-9) -> int:
    """Index of ``mu`` in ``regimes_array``. Raises unless the match is unique.

    Works for both a scalar sweep, where ``regimes_array`` is (R,), and a
    two-parameter grid, where it is (R, 2).
    """
    arr = np.asarray(regimes_array, dtype=float)
    if arr.ndim == 1:
        target = float(np.atleast_1d(np.asarray(mu, dtype=float)).ravel()[-1]
                       if np.size(mu) == 1 else np.nan)
        if not np.isfinite(target):
            raise ValueError(
                f"regimes_array is a scalar sweep but mu={mu!r} is not scalar"
            )
        hits = np.where(np.isclose(arr, target, rtol=rtol, atol=1e-12))[0]
    else:
        target = _as_pair(mu)
        hits = np.where(np.all(np.isclose(arr, target, rtol=rtol, atol=1e-12), axis=1))[0]
    if len(hits) != 1:
        raise ValueError(f"Could not uniquely find regime {mu!r}. Matches: {hits}")
    return int(hits[0])


def get_regime(data_by_regime: np.ndarray, regimes_array: np.ndarray, mu) -> np.ndarray:
    """Trajectory for one regime, shape (T, n_state)."""
    return data_by_regime[find_regime_index(regimes_array, mu)]


def regime_label(mu, parameter_name: str | None = None) -> str:
    r"""LaTeX label.

    >>> regime_label(0.059, "k")
    '$k=0.0590$'
    >>> regime_label((0.030, 0.059))
    '$F=0.0300,\\ k=0.0590$'
    """
    if np.size(mu) == 1:
        if parameter_name is None:
            raise ValueError("a scalar regime label needs parameter_name")
        return f"${parameter_name}={float(np.ravel(mu)[0]):.4f}$"
    F, k = _as_pair(mu)
    if parameter_name is not None:
        return f"${parameter_name}={ {'F': F, 'k': k}[parameter_name]:.4f}$"
    return f"$F={F:.4f},\\ k={k:.4f}$"


def regime_token(mu, parameter_name: str | None = None) -> str:
    """Filename-safe token.

    >>> regime_token(0.059, "k")
    'k0p0590'
    >>> regime_token((0.030, 0.059))
    'F0p0300_k0p0590'
    """
    def _fmt(name, val):
        return f"{name}{f'{val:.4f}'.replace('-', 'm').replace('.', 'p')}"

    if np.size(mu) == 1:
        if parameter_name is None:
            raise ValueError("a scalar regime token needs parameter_name")
        return _fmt(parameter_name, float(np.ravel(mu)[0]))
    F, k = _as_pair(mu)
    if parameter_name is not None:
        return _fmt(parameter_name, {"F": F, "k": k}[parameter_name])
    return _fmt("F", F) + "_" + _fmt("k", k)


# --------------------------------------------------------------------------- #
# Grid, flattening, sensors
# --------------------------------------------------------------------------- #

def make_grid(cfg: GrayScottSimConfig) -> dict:
    """Spatial metadata, the two-dimensional analogue of the Burgers ``x``."""
    step = cfg.dx * cfg.output_downsample
    return {
        "y": (np.arange(cfg.ny_out) * step).astype(float),
        "x": (np.arange(cfg.nx_out) * step).astype(float),
        "ny": int(cfg.ny_out),
        "nx": int(cfg.nx_out),
        "channels": tuple(cfg.channels),
        "n_channels": int(cfg.n_channels),
        "n_state": int(cfg.n_state),
        "dx": float(step),
    }


def flatten_field(field: np.ndarray) -> np.ndarray:
    """(..., T, ny, nx, C) -> (..., T, C*ny*nx), channel-major."""
    *lead, T, ny, nx, C = field.shape
    return np.moveaxis(field, -1, -3).reshape(*lead, T, C * ny * nx)


def reshape_state(X: np.ndarray, grid: dict) -> np.ndarray:
    """(..., n_state) or (..., T, n_state) -> (..., [T,] ny, nx, C).

    Needed wherever the Burgers notebook does ``plt.plot(x_grid, ...)`` on a
    128-vector; the Gray-Scott analogue is ``imshow`` on each channel.
    """
    ny, nx, C = grid["ny"], grid["nx"], grid["n_channels"]
    if X.shape[-1] != C * ny * nx:
        raise ValueError(f"last axis {X.shape[-1]} != {C}*{ny}*{nx}")
    resh = X.reshape(*X.shape[:-1], C, ny, nx)
    return np.moveaxis(resh, -3, -1)


def sensor_locations_2d(
    grid: dict,
    num_sensors: int,
    *,
    sensor_channels: Sequence[str] = ("v",),
    seed: int = 0,
    min_separation: int = 0,
) -> np.ndarray:
    """Flat sensor indices into the state vector, drawn once and shared.

    The two-dimensional replacement for ``np.linspace(0, nx-1, num_sensors)``.
    Defaults to sensing the pattern variable ``v`` only, which is the partially
    observed setting: the decoder must reconstruct ``u`` from ``v`` alone. Pass
    ``("u", "v")`` for the fully observed ablation.

    Parameters
    ----------
    min_separation
        Chebyshev-distance floor between sensors in output cells. Set to roughly
        half the pattern wavelength to avoid spending several sensors inside one
        spot.
    """
    channels = tuple(grid["channels"])
    for c in sensor_channels:
        if c not in channels:
            raise ValueError(f"sensor channel {c!r} not in state channels {channels}")

    ny, nx = grid["ny"], grid["nx"]
    per_plane = ny * nx
    rng = np.random.default_rng(seed)

    base, rem = divmod(num_sensors, len(sensor_channels))
    idx: list[int] = []

    for j, c in enumerate(sensor_channels):
        want = base + (1 if j < rem else 0)
        offset = channels.index(c) * per_plane
        chosen: list[tuple[int, int]] = []
        attempts, max_attempts = 0, 400 * max(want, 1)
        while len(chosen) < want and attempts < max_attempts:
            attempts += 1
            y, x = int(rng.integers(0, ny)), int(rng.integers(0, nx))
            if (y, x) in chosen:
                continue
            if min_separation > 0 and any(
                max(abs(y - yy), abs(x - xx)) < min_separation for yy, xx in chosen
            ):
                continue
            chosen.append((y, x))
        if len(chosen) < want:
            raise RuntimeError(
                f"could not place {want} sensors with min_separation="
                f"{min_separation} on {ny}x{nx}; lower min_separation"
            )
        idx.extend(offset + y * nx + x for y, x in chosen)

    return np.sort(np.asarray(idx, dtype=np.int64))


def channel_scale_report(data_by_regime: np.ndarray, grid: dict) -> dict:
    """Per-channel magnitude summary.

    u sits near 1 while v sits near 0.2, an order of magnitude apart. If
    ``model._scaler`` is a per-feature min-max scaler this is handled
    automatically; if it is global, the reconstruction loss is dominated by u
    and the decoder learns to ignore the pattern variable. Check which before
    training, and inspect decoded v separately from decoded u regardless.
    """
    fields = reshape_state(data_by_regime, grid)
    out = {}
    for c, name in enumerate(grid["channels"]):
        arr = fields[..., c]
        out[name] = {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "range": float(arr.max() - arr.min()),
        }
    names = list(grid["channels"])
    if len(names) == 2:
        r = out[names[0]]["range"] / max(out[names[1]]["range"], 1e-12)
        out["range_ratio"] = float(r)
    return out


# --------------------------------------------------------------------------- #
# Initial condition
# --------------------------------------------------------------------------- #

def make_initial_condition(cfg: GrayScottSimConfig) -> tuple[np.ndarray, np.ndarray]:
    """(u0, v0), each (ny, nx), identical for every regime.

    The trivial state (u, v) = (1, 0) is linearly stable, so a finite-amplitude
    seed is required; without one every regime decays to the same dead field.
    """
    ny, nx = cfg.ny, cfg.nx
    rng = np.random.default_rng(cfg.ic_seed)
    u = np.ones((ny, nx), dtype=np.float64)
    v = np.zeros((ny, nx), dtype=np.float64)

    if cfg.ic_kind == "center_square":
        ry = max(1, int(cfg.ic_patch_frac * ny / 2))
        rx = max(1, int(cfg.ic_patch_frac * nx / 2))
        cy, cx = ny // 2, nx // 2
        sl = (slice(cy - ry, cy + ry), slice(cx - rx, cx + rx))
        u[sl], v[sl] = 0.50, 0.25
    else:
        ry = max(1, int(cfg.ic_blob_frac * ny / 2))
        rx = max(1, int(cfg.ic_blob_frac * nx / 2))
        for _ in range(cfg.ic_n_blobs):
            cy = int(rng.integers(ry, ny - ry))
            cx = int(rng.integers(rx, nx - rx))
            sl = (slice(cy - ry, cy + ry), slice(cx - rx, cx + rx))
            u[sl], v[sl] = 0.50, 0.25

    if cfg.ic_noise > 0.0:
        u += cfg.ic_noise * rng.standard_normal((ny, nx))
        v += cfg.ic_noise * rng.standard_normal((ny, nx))

    np.clip(u, 0.0, 1.0, out=u)
    np.clip(v, 0.0, 1.0, out=v)
    return u, v


# --------------------------------------------------------------------------- #
# Solver
# --------------------------------------------------------------------------- #
# Strang splitting: exact Fourier diffusion half-steps around an RK4 reaction
# step. Second-order in dt with no CFL restriction of the form D dt / dx^2 < 1/4,
# unlike the explicit five-point-Laplacian implementations common for this
# system. The reaction Jacobian has spectral radius O(max(F + k, u v)) = O(1)
# here, so dt_sim = 1 with RK4 sits well inside the stability region.

def _half_step_propagators(cfg: GrayScottSimConfig) -> tuple[np.ndarray, np.ndarray]:
    kx = 2.0 * np.pi * np.fft.rfftfreq(cfg.nx, d=cfg.dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(cfg.ny, d=cfg.dx)
    KX, KY = np.meshgrid(kx, ky, indexing="xy")
    k2 = KX**2 + KY**2
    half = 0.5 * cfg.dt_sim
    return np.exp(-cfg.du * k2 * half), np.exp(-cfg.dv * k2 * half)


def _diffuse_half(u, v, mult_u, mult_v, shape):
    u = np.fft.irfft2(np.fft.rfft2(u) * mult_u, s=shape)
    v = np.fft.irfft2(np.fft.rfft2(v) * mult_v, s=shape)
    return u, v


def _reaction_rhs(u, v, F, k):
    uvv = u * v * v
    return -uvv + F * (1.0 - u), uvv - (F + k) * v


def _reaction_rk4(u, v, F, k, h, n_sub):
    hs = h / n_sub
    for _ in range(n_sub):
        a_u, a_v = _reaction_rhs(u, v, F, k)
        b_u, b_v = _reaction_rhs(u + 0.5 * hs * a_u, v + 0.5 * hs * a_v, F, k)
        c_u, c_v = _reaction_rhs(u + 0.5 * hs * b_u, v + 0.5 * hs * b_v, F, k)
        d_u, d_v = _reaction_rhs(u + hs * c_u, v + hs * c_v, F, k)
        u = u + (hs / 6.0) * (a_u + 2.0 * b_u + 2.0 * c_u + d_u)
        v = v + (hs / 6.0) * (a_v + 2.0 * b_v + 2.0 * c_v + d_v)
    return u, v


def simulate_gray_scott(
    F: float,
    k: float,
    cfg: GrayScottSimConfig | None = None,
    *,
    u0: np.ndarray | None = None,
    v0: np.ndarray | None = None,
) -> np.ndarray:
    """Integrate one regime. Returns (n_snapshots, ny_out, nx_out, n_channels)."""
    cfg = cfg or GrayScottSimConfig()
    cfg.validate()

    if u0 is None or v0 is None:
        u0, v0 = make_initial_condition(cfg)
    u = np.array(u0, dtype=np.float64, copy=True)
    v = np.array(v0, dtype=np.float64, copy=True)

    mult_u, mult_v = _half_step_propagators(cfg)
    shape = (cfg.ny, cfg.nx)
    ds, n_sub = cfg.output_downsample, cfg.n_reaction_substeps

    out = np.empty(
        (cfg.n_snapshots, cfg.ny_out, cfg.nx_out, cfg.n_channels), dtype=cfg.dtype
    )
    ch_pos = {"u": 0, "v": 1}

    for step in range(cfg.total_steps):
        u, v = _diffuse_half(u, v, mult_u, mult_v, shape)
        u, v = _reaction_rk4(u, v, F, k, cfg.dt_sim, n_sub)
        u, v = _diffuse_half(u, v, mult_u, mult_v, shape)

        if step >= cfg.n_burn:
            rel = step - cfg.n_burn
            if rel % cfg.save_every == 0:
                i = rel // cfg.save_every
                if i < cfg.n_snapshots:
                    pair = (u[::ds, ::ds], v[::ds, ::ds])
                    for c, name in enumerate(cfg.channels):
                        out[i, :, :, c] = pair[ch_pos[name]]

        if step % 500 == 0 and not (np.isfinite(u).all() and np.isfinite(v).all()):
            raise FloatingPointError(
                f"non-finite state at step {step} for (F={F}, k={k}); "
                "check dt_sim, du/dv, n_reaction_substeps"
            )

    return out


# --------------------------------------------------------------------------- #
# Regime diagnostics
# --------------------------------------------------------------------------- #

def _radial_power_spectrum(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ny, nx = frame.shape
    p = np.abs(np.fft.fftshift(np.fft.fft2(frame - frame.mean()))) ** 2
    yy, xx = np.indices((ny, nx))
    r = np.hypot(yy - ny // 2, xx - nx // 2).astype(int)
    nb = min(ny, nx) // 2
    radial = np.bincount(r.ravel(), weights=p.ravel(), minlength=nb)[:nb]
    counts = np.bincount(r.ravel(), minlength=nb)[:nb]
    return np.arange(nb), radial / np.maximum(counts, 1)


def summarize_regime(field: np.ndarray, channels: Sequence[str] = ("u", "v")) -> dict:
    """Diagnostics for one trajectory of shape (T, ny, nx, C).

    Keys
    ----
    alive
        False if the pattern variable decayed to the trivial state.
    stationarity
        Mean over t of ||X_{t+1} - X_t|| / ||X_t||. Below ``MIN_STATIONARITY``
        the window is a fixed point and rollout error is uninformative for every
        method, pooled baseline included.
    dominant_wavenumber
        Peak of the radially averaged power spectrum of the final pattern frame.
        A discontinuous jump across a sweep signals a crossed bifurcation.
    """
    T = field.shape[0]
    flat = field.reshape(T, -1).astype(np.float64)
    dX = np.linalg.norm(np.diff(flat, axis=0), axis=1)
    nX = np.linalg.norm(flat[:-1], axis=1)
    stationarity = float(np.mean(dX / np.maximum(nX, 1e-12)))

    ci = channels.index("v") if "v" in channels else 0
    pat = field[..., ci].astype(np.float64)
    kb, radial = _radial_power_spectrum(pat[-1])
    dominant = int(kb[1:][np.argmax(radial[1:])]) if len(radial) > 2 else 0

    return {
        "alive": bool(pat.max() > 1e-3 and pat.std() > 1e-4),
        "stationarity": stationarity,
        "dominant_wavenumber": dominant,
        "pattern_mean": float(pat.mean()),
        "pattern_std": float(pat.std()),
        "spatial_std_final": float(pat[-1].std()),
    }


def scan_parameter_plane(
    F_values: Iterable[float],
    k_values: Iterable[float],
    cfg: GrayScottSimConfig | None = None,
    *,
    verbose: bool = True,
) -> list[dict]:
    """Cheap screening sweep, for locating a usable band before committing.

    Pass a coarse cfg (nx = ny = 64, n_snapshots = 150, output_downsample = 1)
    and read off ``alive``, ``stationarity``, and ``dominant_wavenumber``. Pick
    a sweep along a line where all three vary smoothly.
    """
    cfg = cfg or GrayScottSimConfig(
        nx=64, ny=64, n_burn=1500, n_snapshots=150, save_every=10,
        output_downsample=1,
    )
    rows = []
    for F in F_values:
        for k in k_values:
            stats = summarize_regime(simulate_gray_scott(F, k, cfg), cfg.channels)
            stats.update(F=float(F), k=float(k))
            stats["usable"] = bool(
                stats["alive"] and stats["stationarity"] > MIN_STATIONARITY
            )
            rows.append(stats)
            if verbose:
                print(
                    f"[{'ok  ' if stats['usable'] else 'DROP'}] "
                    f"F={F:.4f} k={k:.4f} "
                    f"stationarity={stats['stationarity']:.3e} "
                    f"kdom={stats['dominant_wavenumber']:3d} "
                    f"v_std={stats['pattern_std']:.4f}"
                )
    return rows


def report_regimes(diagnostics: Sequence[dict], varying: Sequence[str] | None = None) -> None:
    """Compact per-regime table, for the notebook's data-generation cell."""
    names = list(varying) if varying else list(PARAM_NAMES)
    head = "".join(f"{n:>10}" for n in names)
    print(f"{'role':<8}{head}{'station.':>12}{'kdom':>6}{'v_std':>10}")
    for d in diagnostics:
        role = "source" if d.get("is_source", True) else "test"
        vals = "".join(f"{d[n]:>10.4f}" for n in names)
        print(
            f"{role:<8}{vals}{d['stationarity']:>12.3e}"
            f"{d['dominant_wavenumber']:>6d}{d['pattern_std']:>10.4f}"
        )


# --------------------------------------------------------------------------- #
# Dataset interface (burgers-compatible)
# --------------------------------------------------------------------------- #

def generate_parametric_gray_scott_dataset(
    regimes,
    parameter_name: str | None = None,
    cfg: GrayScottSimConfig | None = None,
    *,
    F: float = 0.030,
    k: float = 0.059,
    train_regimes=None,
    strict: bool = True,
    verbose: bool = True,
    **overrides,
):
    """Generate trajectories for a sweep of Gray-Scott regimes.

    Two calling conventions, matching the two notebooks.

    **Single parameter.** Pass ``parameter_name`` in ``{"F", "k"}`` and a list of
    scalar ``regimes``. The named coordinate is swept; the other is frozen at
    the ``F`` or ``k`` keyword. ``regimes_array`` comes back as a scalar (R,)
    vector, so every downstream ``float(mu)``, ``groupby("mu")``, and
    ``sort_values("mu")`` behaves exactly as in the Burgers and Duffing
    notebooks.

    **Two parameters.** Leave ``parameter_name`` as ``None`` and pass (F, k)
    pairs. ``regimes_array`` comes back as (R, 2).

    Parameters
    ----------
    regimes
        Scalars (single-parameter mode) or (F, k) pairs. Order fixes the row
        order of ``regimes_array``.
    cfg
        Simulation configuration. Any keyword in ``overrides`` (nx,
        n_snapshots, output_downsample, ...) is applied on top, so the notebook
        can pass scalars straight from its config dict.
    F, k
        Default parameter values. In single-parameter mode the swept coordinate
        overrides its default, exactly as the Duffing generator treats its
        ``delta``/``gamma``/``omega`` keywords.
    train_regimes
        Optional, used only to tag the printed diagnostics table.
    strict
        Raise on dead or effectively stationary regimes. Set False only for
        deliberate failure-mode experiments.

    Returns
    -------
    data_by_regime : (R, T, n_state) float32
    regimes_array  : (R,) or (R, 2) float64
    grid           : dict of spatial metadata
    time           : (T,) float64, spacing ``cfg.dt_out``
    dt             : float, equal to ``cfg.dt_out``
    """
    cfg = cfg or GrayScottSimConfig()
    if overrides:
        cfg = GrayScottSimConfig(**{**asdict(cfg), **overrides})
    cfg.validate()

    if parameter_name is not None and parameter_name not in ALL_PARAM_NAMES:
        raise ValueError(f"parameter_name must be one of {ALL_PARAM_NAMES}")

    diffusion_sweep = parameter_name in DIFFUSION_PARAM_NAMES

    raw = np.asarray(regimes, dtype=float)
    scalar_mode = parameter_name is not None
    if scalar_mode and raw.ndim != 1:
        raise ValueError(
            f"parameter_name={parameter_name!r} expects scalar regimes, "
            f"got array of shape {raw.shape}"
        )
    if not scalar_mode and (raw.ndim != 2 or raw.shape[1] != 2):
        raise ValueError(
            "without parameter_name, regimes must be (F, k) pairs; "
            f"got array of shape {raw.shape}"
        )

    if diffusion_sweep:
        pairs = np.tile([F, k], (len(raw.ravel()), 1))
    else:
        pairs = regimes_to_pairs(raw, parameter_name, F, k)

    R = len(pairs)
    if R == 0:
        raise ValueError("no regimes given")

    regimes_array = (np.asarray(raw, dtype=np.float64).ravel() if scalar_mode
                     else pairs.astype(np.float64))

    if train_regimes is None:
        train_keys = {i for i in range(R)}
    else:
        if diffusion_sweep:
            train_pairs = np.tile([F, k], (len(train_regimes), 1))
        else:
            train_pairs = regimes_to_pairs(
                np.asarray(train_regimes, dtype=float), parameter_name, F, k
            )
        if diffusion_sweep:
            train_vals = set(np.round(np.asarray(train_regimes, dtype=float), 12))
            train_keys = {
                i for i, v in enumerate(raw.ravel())
                if round(float(v), 12) in train_vals
            }
        else:
            train_keys = {
                i for i in range(R)
                if any(np.allclose(pairs[i], tp, atol=1e-12) for tp in train_pairs)
            }

    varying = [parameter_name] if scalar_mode else (
        varying_parameters(pairs) or list(PARAM_NAMES)
    )

    u0, v0 = make_initial_condition(cfg)  # shared across regimes, by design
    grid = make_grid(cfg)

    data_by_regime = np.empty((R, cfg.n_snapshots, cfg.n_state), dtype=cfg.dtype)
    diagnostics = []

    for i, (F_i, k_i) in enumerate(pairs):
        F_i, k_i = float(F_i), float(k_i)

        if diffusion_sweep:
            diff_val = float(raw.ravel()[i])
            cfg_i = GrayScottSimConfig(**{**asdict(cfg), parameter_name: diff_val})
            if verbose:
                print(f"[{i + 1}/{R}] F={F_i:.4f} k={k_i:.4f} {parameter_name}={diff_val:.4f}", flush=True)
            traj = simulate_gray_scott(F_i, k_i, cfg_i, u0=u0, v0=v0)
        else:
            if verbose:
                print(f"[{i + 1}/{R}] F={F_i:.4f} k={k_i:.4f}", flush=True)
            traj = simulate_gray_scott(F_i, k_i, cfg, u0=u0, v0=v0)
        data_by_regime[i] = flatten_field(traj)

        stats = summarize_regime(traj, cfg.channels)
        stats.update(F=F_i, k=k_i, is_source=bool(i in train_keys))
        if diffusion_sweep:
            stats[parameter_name] = float(raw.ravel()[i])
        diagnostics.append(stats)
        if strict:
            if not stats["alive"]:
                raise RuntimeError(
                    f"regime (F={F_i}, k={k_i}) decayed to the trivial state; drop it "
                    "or lengthen the recording window"
                )
            if stats["stationarity"] < MIN_STATIONARITY:
                raise RuntimeError(
                    f"regime (F={F_i}, k={k_i}) is effectively stationary "
                    f"({stats['stationarity']:.3e} < {MIN_STATIONARITY:.1e}). "
                    "Rollout metrics on this window are uninformative. Reduce "
                    "n_burn to capture the formation transient, or move to a "
                    "non-stationary regime."
                )

    kdom = [d["dominant_wavenumber"] for d in diagnostics]
    if verbose:
        print()
        report_regimes(diagnostics, varying)
        if len(set(kdom)) > 1:
            print(
                f"\n[warn] dominant wavenumber varies across the sweep: {kdom}. "
                "A jump indicates a crossed bifurcation, which violates the "
                "smooth-family assumption behind PCA context conditioning. "
                "Confirm this is intentional."
            )

    time = np.arange(cfg.n_snapshots, dtype=np.float64) * cfg.dt_out

    grid["diagnostics"] = diagnostics
    grid["sim_config"] = asdict(cfg)
    grid["time_rescale"] = cfg.time_rescale
    grid["dt_raw"] = cfg.dt_raw
    grid["varying"] = varying
    grid["parameter_name"] = parameter_name
    grid["regime_pairs"] = pairs.tolist()
    grid["F_default"] = float(F)
    grid["k_default"] = float(k)

    return data_by_regime, regimes_array, grid, time, float(cfg.dt_out)


def save_gray_scott_dataset(
    path: str | Path,
    data_by_regime: np.ndarray,
    regimes: np.ndarray,
    grid: dict,
    time: np.ndarray,
    dt: float,
    compress: bool = False,
) -> Path:
    """Write to .npz. Mirrors ``burgers.save_burgers_dataset``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    array_keys = ("y", "x")
    meta = {k: v for k, v in grid.items() if k not in array_keys}

    payload = {
        "data_by_regime": np.asarray(data_by_regime),
        "regimes": np.asarray(regimes, dtype=np.float64),
        "grid_y": np.asarray(grid["y"], dtype=np.float64),
        "grid_x": np.asarray(grid["x"], dtype=np.float64),
        "time": np.asarray(time, dtype=np.float64),
        "dt": np.asarray(float(dt)),
        "grid_meta_json": np.asarray(json.dumps(meta, default=str)),
    }
    (np.savez_compressed if compress else np.savez)(path, **payload)
    return path


def load_gray_scott_dataset(path: str | Path):
    """Read a dataset written by ``save_gray_scott_dataset``.

    Returns the same 5-tuple as ``generate_parametric_gray_scott_dataset``.
    """
    with np.load(Path(path), allow_pickle=False) as z:
        grid = json.loads(str(z["grid_meta_json"]))
        grid["y"] = z["grid_y"]
        grid["x"] = z["grid_x"]
        grid["channels"] = tuple(grid["channels"])
        return (
            z["data_by_regime"],
            z["regimes"],
            grid,
            z["time"],
            float(z["dt"]),
        )


# --------------------------------------------------------------------------- #
# Family diagnostic and parameter recovery (§10)
# --------------------------------------------------------------------------- #

def parameter_features(
    regimes_array,
    kind: str = "linear",
    *,
    parameter_name: str | None = None,
    F: float | None = None,
    k: float | None = None,
) -> np.ndarray:
    """Design matrix mapping (F, k) to regression features for c.

    The Burgers notebook exploits ``c_1`` being affine in nu^{-1/2}, which is
    derivable from the equation. **There is no analogous closed form for
    (F, k).** These are empirical bases only; report R^2 and do not present the
    fit as a physical scaling law.

    kind
        "linear"    [1, F, k]                    (3 terms, needs R >= 3)
        "quadratic" [1, F, k, F^2, Fk, k^2]      (6 terms, needs R >= 6)
        "reaction"  [1, F, k, F+k, F/(F+k)]      (5 terms; F+k is the decay rate
                    of v and F/(F+k) is the well-mixed steady-state group, so
                    this basis is at least motivated rather than arbitrary)
    """
    if parameter_name in DIFFUSION_PARAM_NAMES:
        v = np.atleast_1d(np.asarray(regimes_array, dtype=float)).ravel()
        one = np.ones_like(v)
        if kind == "linear":
            return np.column_stack([one, v])
        if kind == "quadratic":
            return np.column_stack([one, v, v ** 2])
        raise ValueError(
            f"feature kind {kind!r} is not defined for a {parameter_name} sweep"
        )

    arr = regimes_to_pairs(regimes_array, parameter_name, F, k)
    Fv, kv = arr[:, 0], arr[:, 1]
    one = np.ones_like(Fv)
    if kind == "linear":
        cols = [one, Fv, kv]
    elif kind == "quadratic":
        cols = [one, Fv, kv, Fv**2, Fv * kv, kv**2]
    elif kind == "reaction":
        s = Fv + kv
        cols = [one, Fv, kv, s, Fv / np.maximum(s, 1e-12)]
    else:
        raise ValueError(f"unknown feature kind {kind!r}")
    cols = np.column_stack(cols)

    # In a single-parameter sweep the frozen coordinate is constant, so its
    # column is collinear with the intercept and the design matrix is rank
    # deficient. Drop the dead columns rather than relying on lstsq to make an
    # arbitrary choice among equivalent solutions.
    if parameter_name is not None:
        keep = [0] + [j for j in range(1, cols.shape[1])
                      if np.ptp(cols[:, j]) > 1e-12 * max(abs(cols[:, j]).max(), 1.0)]
        cols = cols[:, keep]
    return cols


def fit_context_parameter_map(
    regimes_array,
    c_train: np.ndarray,
    *,
    kind: str = "linear",
    ridge: float = 0.0,
    parameter_name: str | None = None,
    F: float | None = None,
    k: float | None = None,
) -> dict:
    """Least-squares fit of c ~ Phi(mu) A on the source regimes.

    ``c_train`` is ``gen.c_train`` from the context generator, shape (R, m).
    Returns the coefficients, per-coordinate R^2, and the fitted values, so the
    single-parameter notebook can plot c_j against its sweep axis and the
    multi-parameter notebook can scatter c_j over the (F, k) plane.
    """
    Phi = parameter_features(regimes_array, kind,
                             parameter_name=parameter_name, F=F, k=k)
    C = np.atleast_2d(np.asarray(c_train, dtype=float))
    if C.shape[0] != Phi.shape[0]:
        raise ValueError(f"c_train has {C.shape[0]} rows, expected {Phi.shape[0]}")
    if Phi.shape[0] < Phi.shape[1]:
        raise ValueError(
            f"feature kind {kind!r} needs at least {Phi.shape[1]} source regimes, "
            f"got {Phi.shape[0]}; use kind='linear' or enlarge the source grid"
        )

    # F and k are O(0.05), so the Gram matrix spans ~6 orders of magnitude and
    # even a tiny absolute ridge perturbs the fit at the 1e-7 level. Solve by
    # lstsq when unregularized; scale the ridge to the Gram trace otherwise.
    if ridge == 0.0:
        A = np.linalg.lstsq(Phi, C, rcond=None)[0]
    else:
        G0 = Phi.T @ Phi
        G = G0 + ridge * (np.trace(G0) / Phi.shape[1]) * np.eye(Phi.shape[1])
        A = np.linalg.solve(G, Phi.T @ C)
    C_hat = Phi @ A
    resid = C - C_hat
    r2 = 1.0 - resid.var(axis=0) / np.maximum(C.var(axis=0), 1e-30)

    return {
        "kind": kind,
        "coef": A,
        "r2": r2,
        "c_hat": C_hat,
        "residual_rms": float(np.sqrt((resid**2).mean())),
        "parameter_name": parameter_name,
        "F": F,
        "k": k,
    }


def invert_context_parameter(
    fit: dict,
    c_star: np.ndarray,
    *,
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
    n_grid: int = 401,
) -> np.ndarray:
    """Recover mu_hat = (F, k) from an inferred context vector.

    Inverts the fitted map by dense search over the (F, k) box, which is robust
    for a two-dimensional parameter and avoids any dependence on the basis being
    invertible in closed form. This is the Gray-Scott analogue of the Burgers
    viscosity-recovery number, and the two-dimensional version is the stronger
    claim: a family base carrying no test information is far less likely to land
    near the truth in two dimensions than in one.

    Report the error per coordinate, relative to each coordinate's own scale.
    A single scalar error over (F, k) is meaningless because F and k differ in
    magnitude and in dynamical sensitivity.
    """
    DEFAULT_BOUNDS = {"F": (0.010, 0.070), "k": (0.045, 0.070),
                      "du": (0.100, 0.240), "dv": (0.050, 0.100)}
    pname = fit.get("parameter_name")
    target = np.atleast_1d(np.asarray(c_star, dtype=float)).ravel()

    if pname is not None:
        lo, hi = bounds if bounds is not None else DEFAULT_BOUNDS[pname]
        cand = np.linspace(lo, hi, n_grid)
        Phi = parameter_features(cand, fit["kind"], parameter_name=pname,
                                 F=fit.get("F"), k=fit.get("k"))
        pred = Phi @ fit["coef"]
        if pred.shape[1] != target.size:
            raise ValueError(
                f"c_star has {target.size} components, fitted map produces "
                f"{pred.shape[1]}"
            )
        return float(cand[int(np.argmin(((pred - target) ** 2).sum(axis=1)))])

    if bounds is None:
        bounds = (DEFAULT_BOUNDS["F"], DEFAULT_BOUNDS["k"])
    (F_lo, F_hi), (k_lo, k_hi) = bounds
    Fg = np.linspace(F_lo, F_hi, n_grid)
    kg = np.linspace(k_lo, k_hi, n_grid)
    FF, KK = np.meshgrid(Fg, kg, indexing="ij")
    cand = np.column_stack([FF.ravel(), KK.ravel()])

    Phi = parameter_features(cand, fit["kind"])
    pred = Phi @ fit["coef"]
    if pred.shape[1] != target.size:
        raise ValueError(
            f"c_star has {target.size} components, fitted map produces {pred.shape[1]}"
        )
    return cand[int(np.argmin(((pred - target) ** 2).sum(axis=1)))]


# --------------------------------------------------------------------------- #
# Self-check
# --------------------------------------------------------------------------- #

def _self_check() -> None:
    """Run as ``python -m psindy_shred_tta.gray_scott``."""
    cfg = GrayScottSimConfig(
        nx=32, ny=32, n_burn=100, n_snapshots=24, save_every=5,
        output_downsample=1,
    )

    # 1. Diffusion propagator conserves mass and does not amplify variance.
    u0, v0 = make_initial_condition(cfg)
    mu_, mv_ = _half_step_propagators(cfg)
    u1, v1 = _diffuse_half(u0, v0, mu_, mv_, (cfg.ny, cfg.nx))
    assert abs(u1.sum() - u0.sum()) < 1e-8 * abs(u0.sum())
    assert u1.std() <= u0.std() + 1e-12

    # 2. Reaction step preserves the trivial fixed point (1, 0).
    ru, rv = _reaction_rk4(np.ones((4, 4)), np.zeros((4, 4)), 0.03, 0.06, 1.0, 1)
    assert np.allclose(ru, 1.0, atol=1e-12) and np.allclose(rv, 0.0, atol=1e-12)

    # 3a. Single-parameter mode: scalar regimes in, scalar regimes_array out.
    k_regimes = [0.058, 0.060, 0.062]
    data, regimes_array, grid, time, dt = generate_parametric_gray_scott_dataset(
        regimes=k_regimes, parameter_name="k", cfg=cfg, F=0.030,
        train_regimes=k_regimes[:2], strict=False, verbose=False,
    )
    assert data.shape == (3, 24, 2 * 32 * 32), data.shape
    assert regimes_array.shape == (3,), regimes_array.shape
    assert grid["parameter_name"] == "k" and grid["F_default"] == 0.030
    assert [d["is_source"] for d in grid["diagnostics"]] == [True, True, False]
    assert dt == cfg.dt_out and np.isclose(time[1] - time[0], cfg.dt_out)

    # 3b. The frozen coordinate really is frozen.
    assert all(np.isclose(p[0], 0.030) for p in grid["regime_pairs"])
    assert [p[1] for p in grid["regime_pairs"]] == k_regimes

    # 3c. Two-parameter mode still works, with (R, 2) regimes.
    multi = grid_sweep([0.028, 0.030], [0.058, 0.060])
    _, ra2, _, _, _ = generate_parametric_gray_scott_dataset(
        regimes=multi, cfg=cfg, strict=False, verbose=False
    )
    assert ra2.shape == (4, 2)
    assert varying_parameters(ra2) == ["F", "k"]

    # 3d. Mode mismatches fail loudly rather than silently reinterpreting.
    for bad in (dict(regimes=multi, parameter_name="k"), dict(regimes=k_regimes)):
        try:
            generate_parametric_gray_scott_dataset(
                cfg=cfg, strict=False, verbose=False, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"mode mismatch should raise: {bad.keys()}")

    # 4. Duffing/Burgers-style concatenation for pooled training.
    load_X = np.concatenate(
        [get_regime(data, regimes_array, m) for m in k_regimes], axis=0)
    assert load_X.shape == (72, 2048), load_X.shape

    # 5. Scalar regime addressing and labelling.
    assert find_regime_index(regimes_array, 0.060) == 1
    assert regime_token(0.060, "k") == "k0p0600"
    assert regime_label(0.060, "k") == "$k=0.0600$"
    assert regime_token((0.030, 0.060)) == "F0p0300_k0p0600"
    try:
        find_regime_index(regimes_array, 0.099)
    except ValueError:
        pass
    else:
        raise AssertionError("missing regime should raise")

    # 6. Reshape round trip, needed for every 2D field plot.
    back = reshape_state(data[0], grid)
    assert back.shape == (24, 32, 32, 2)
    assert np.allclose(flatten_field(back[None])[0], data[0], atol=1e-6)

    # 7. Sensors land in the requested channel block, no duplicates.
    idx = sensor_locations_2d(grid, 16, sensor_channels=("v",), seed=1)
    assert idx.min() >= 32 * 32 and idx.max() < 2 * 32 * 32
    assert len(np.unique(idx)) == 16
    idx2 = sensor_locations_2d(grid, 16, sensor_channels=("u", "v"), seed=1)
    assert (idx2 < 32 * 32).sum() == 8

    # 8. Shared initial condition, so mu is the only thing that varies.
    assert np.array_equal(make_initial_condition(cfg)[0], u0)

    # 9. Save/load round trip preserves the full 5-tuple.
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = save_gray_scott_dataset(Path(d) / "gs.npz", data, regimes_array,
                                    grid, time, dt)
        d2, r2_, g2, t2, dt2 = load_gray_scott_dataset(p)
        assert np.array_equal(d2, data) and np.array_equal(r2_, regimes_array)
        assert np.allclose(t2, time) and dt2 == dt
        assert g2["channels"] == grid["channels"] and g2["n_state"] == grid["n_state"]

    # 10. Parameter map recovers a known linear relation exactly.
    rng = np.random.default_rng(0)
    mus = np.array(grid_sweep([0.026, 0.030, 0.034], [0.056, 0.059, 0.062]))
    A_true = np.array([[0.5, -0.2], [3.0, 1.0], [-2.0, 4.0]])
    c = parameter_features(mus, "linear") @ A_true
    fit = fit_context_parameter_map(mus, c, kind="linear")
    assert np.all(fit["r2"] > 1 - 1e-10), fit["r2"]
    target = mus[4]
    c_star = parameter_features(target[None], "linear")[0] @ A_true
    rec = invert_context_parameter(fit, c_star, n_grid=601)
    assert np.allclose(rec, target, atol=2e-4), (rec, target)

    # 10b. Single-parameter recovery: 1D search, scalar answer, exact on a
    #      linear ground truth with the frozen coordinate collinear.
    ks = np.array([0.057, 0.058, 0.059, 0.060, 0.061])
    a0, a1 = -1.75, 30.0
    c1 = (a0 + a1 * ks)[:, None]
    fit_k = fit_context_parameter_map(ks, c1, kind="linear",
                                      parameter_name="k", F=0.030)
    assert fit_k["coef"].shape == (2, 1), fit_k["coef"].shape   # dead column dropped
    assert np.all(fit_k["r2"] > 1 - 1e-12), fit_k["r2"]
    k_hat = invert_context_parameter(fit_k, np.array([a0 + a1 * 0.0625]),
                                     bounds=(0.045, 0.070), n_grid=2501)
    assert isinstance(k_hat, float) and abs(k_hat - 0.0625) < 1e-4, k_hat

    # 11. Under-determined feature basis fails loudly rather than silently.
    try:
        fit_context_parameter_map(mus[:4], c[:4], kind="quadratic")
    except ValueError:
        pass
    else:
        raise AssertionError("under-determined fit should raise")

    print("gray_scott self-check passed")


if __name__ == "__main__":
    _self_check()