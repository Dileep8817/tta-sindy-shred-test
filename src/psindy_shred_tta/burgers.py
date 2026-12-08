
# Utilities for generating 1D viscous Burgers' equation data.

from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import scipy.integrate

def burgers_rhs_spectral(t, u, v, k):
    u_hat = np.fft.fft(u)
    ux = np.fft.ifft(1j * k * u_hat).real
    uxx = np.fft.ifft(-(k ** 2) * u_hat).real
    return -u * ux + v * uxx

def default_initial_condition(x: np.ndarray) -> np.ndarray:
    return (np.sin(x) + 0.5 * np.sin(2.0 * x) + 0.25 * np.cos(3.0 * x)).astype(np.float64)

def generate_burgers_trajectory(v, nx=128, T=10.0, dt=0.01, x0=None,
                                rtol=1e-8, atol=1e-10):
    x = np.linspace(0.0, 2.0 * np.pi, nx, endpoint=False)
    dx = float(x[1] - x[0])
    if x0 is None:
        u0 = default_initial_condition(x)
    else:
        u0 = np.asarray(x0, dtype=np.float64)
        if u0.shape != (nx,):
            raise ValueError(f"x0 must have shape ({nx},), got {u0.shape}")
    time = np.arange(0.0, T + 0.5 * dt, dt)
    k = np.fft.fftfreq(nx, d=dx) * 2.0 * np.pi
    sol = scipy.integrate.solve_ivp(
        burgers_rhs_spectral, (float(time[0]), float(time[-1])), u0,
        t_eval=time, args=(float(v), k), method="RK45", rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"Burgers solve failed for v={v}: {sol.message}")
    return (sol.y.T.astype(np.float32), x.astype(np.float32),
            time.astype(np.float32), float(dt))

def generate_parametric_burgers_dataset(regimes: Iterable[float], nx=128, T=10.0,
                                        dt=0.01, rtol=1e-8, atol=1e-10):
    regimes_array = np.array(list(regimes), dtype=np.float32)
    trajectories = []
    x = time = dt_out = None
    for v in regimes_array:
        u, x_curr, time_curr, dt_curr = generate_burgers_trajectory(
            float(v), nx=nx, T=T, dt=dt, rtol=rtol, atol=atol)
        trajectories.append(u)
        if x is None:
            x, time, dt_out = x_curr, time_curr, dt_curr
    data_by_regime = np.stack(trajectories).astype(np.float32)
    return data_by_regime, regimes_array, x, time, float(dt_out)

def save_burgers_dataset(path, data_by_regime, regimes, x, time, dt) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, data_by_regime=data_by_regime.astype(np.float32),
             regimes=regimes.astype(np.float32), x=x.astype(np.float32),
             time=time.astype(np.float32), dt_data=np.array(dt, dtype=np.float32))

def load_burgers_dataset(path):
    d = np.load(path)
    return (d["data_by_regime"], d["regimes"], d["x"], d["time"],
            float(d["dt_data"]))