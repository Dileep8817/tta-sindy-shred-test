# 2D incompressible NS in vorticity form, pseudo-spectral + ETDRK4.
# Kolmogorov flow = same solver with forcing_amp>0, alpha>0.
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np

@dataclass(frozen=True)
class SolverConfig:
    nx: int = 128
    ny: int = 128
    Lx: float = 64.0
    Ly: float = 64.0
    dt: float = 1.0e-3
    save_every: int = 20
    n_snapshots: int = 2000
    alpha: float = 0.0
    forcing_amp: float = 0.0
    forcing_k: int = 0
    ic_kind: str = "random_spectral"
    ic_seed: int = 0
    ic_peak_k: int = 4
    dtype: str = "float32"

    @property
    def dt_out(self) -> float:
        return self.dt * self.save_every

    @property
    def state_dim(self) -> int:
        return self.nx * self.ny

class NavierStokes2D:
    def __init__(self, cfg: SolverConfig, nu: float):
        self.cfg = cfg
        self.nu = float(nu)

        kx = np.fft.fftfreq(cfg.nx, d=cfg.Lx / cfg.nx) * 2.0 * np.pi
        ky = np.fft.fftfreq(cfg.ny, d=cfg.Ly / cfg.ny) * 2.0 * np.pi
        self.KX, self.KY = np.meshgrid(kx, ky, indexing="ij")
        self.K2 = self.KX ** 2 + self.KY ** 2
        self.K2_inv = np.zeros_like(self.K2)
        np.divide(1.0, self.K2, out=self.K2_inv, where=self.K2 > 0)

        kx_max = np.max(np.abs(kx)) * 2.0 / 3.0
        ky_max = np.max(np.abs(ky)) * 2.0 / 3.0
        self.dealias = (np.abs(self.KX) < kx_max) & (np.abs(self.KY) < ky_max)

        self.L = -self.nu * self.K2 - cfg.alpha
        self._setup_etdrk4()
        self.F_hat = self._forcing_hat()

    def _setup_etdrk4(self):
        h, L = self.cfg.dt, self.L
        self.E = np.exp(h * L)
        self.E2 = np.exp(h * L / 2.0)
        M = 32
        theta = np.pi * (np.arange(1, M + 1) - 0.5) / M
        r = np.exp(1j * theta)
        LR = h * L[:, :, None] + r[None, None, :]
        self.Q = h * np.real(np.mean((np.exp(LR / 2.0) - 1.0) / LR, axis=2))
        self.f1 = h * np.real(np.mean(
            (-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR ** 2)) / LR ** 3, axis=2))
        self.f2 = h * np.real(np.mean(
            (2.0 + LR + np.exp(LR) * (-2.0 + LR)) / LR ** 3, axis=2))
        self.f3 = h * np.real(np.mean(
            (-4.0 - 3.0 * LR - LR ** 2 + np.exp(LR) * (4.0 - LR)) / LR ** 3, axis=2))

    def _forcing_hat(self) -> np.ndarray:
        cfg = self.cfg
        if cfg.forcing_amp == 0.0 or cfg.forcing_k == 0:
            return np.zeros_like(self.K2, dtype=complex)
        y = np.linspace(0.0, cfg.Ly, cfg.ny, endpoint=False)
        k_f = 2.0 * np.pi * cfg.forcing_k / cfg.Ly
        f = -cfg.forcing_amp * k_f * np.cos(k_f * y)
        return np.fft.fft2(np.broadcast_to(f[None, :], (cfg.nx, cfg.ny)))

    def _nonlinear(self, w_hat: np.ndarray) -> np.ndarray:
        psi_hat = w_hat * self.K2_inv
        u = np.real(np.fft.ifft2(1j * self.KY * psi_hat))
        v = np.real(np.fft.ifft2(-1j * self.KX * psi_hat))
        wx = np.real(np.fft.ifft2(1j * self.KX * w_hat))
        wy = np.real(np.fft.ifft2(1j * self.KY * w_hat))
        n_hat = np.fft.fft2(-(u * wx + v * wy)) + self.F_hat
        return n_hat * self.dealias

    def step(self, w_hat: np.ndarray) -> np.ndarray:
        Nu = self._nonlinear(w_hat)
        a = self.E2 * w_hat + self.Q * Nu
        Na = self._nonlinear(a)
        b = self.E2 * w_hat + self.Q * Na
        Nb = self._nonlinear(b)
        c = self.E2 * a + self.Q * (2.0 * Nb - Nu)
        Nc = self._nonlinear(c)
        return self.E * w_hat + self.f1 * Nu + 2.0 * self.f2 * (Na + Nb) + self.f3 * Nc

    def initial_condition(self) -> np.ndarray:
        cfg = self.cfg
        if cfg.ic_kind != "random_spectral":
            raise ValueError(f"unknown ic_kind: {cfg.ic_kind}")
        rng = np.random.default_rng(cfg.ic_seed)
        k = np.sqrt(self.K2)
        k0 = 2.0 * np.pi * cfg.ic_peak_k / cfg.Lx
        amp = (k / k0) ** 2 / (1.0 + (k / k0) ** 4) ** 2
        phase = rng.uniform(0.0, 2.0 * np.pi, size=self.K2.shape)
        w = np.real(np.fft.ifft2(amp * np.exp(1j * phase) * self.dealias))
        w -= w.mean()
        return w / np.max(np.abs(w))

    def simulate(self) -> np.ndarray:
        cfg = self.cfg
        w_hat = np.fft.fft2(self.initial_condition())
        out = np.zeros((cfg.n_snapshots, cfg.state_dim), dtype=cfg.dtype)
        out[0] = np.real(np.fft.ifft2(w_hat)).ravel()
        for s in range(1, cfg.n_snapshots):
            for _ in range(cfg.save_every):
                w_hat = self.step(w_hat)
            if not np.all(np.isfinite(w_hat)) or np.max(np.abs(w_hat)) > 1e10:
                raise RuntimeError(f"diverged at snapshot {s} (nu={self.nu})")
            out[s] = np.real(np.fft.ifft2(w_hat)).ravel()
        return out

def solver_config(cfg: dict) -> SolverConfig:
    s = cfg["solver"]
    return SolverConfig(
        nx=s["nx"], ny=s["ny"], Lx=s["Lx"], Ly=s["Ly"], dt=s["dt"],
        save_every=s["save_every"], n_snapshots=s["n_snapshots"],
        alpha=s["alpha"], forcing_amp=s["forcing_amp"], forcing_k=s["forcing_k"],
        ic_kind=s["ic_kind"], ic_seed=s["ic_seed"], ic_peak_k=s["ic_peak_k"],
        dtype=s["dtype"])

def generate(cfg: dict):
    sc = solver_config(cfg)
    regimes = [float(r) for r in cfg["data"]["regimes"]]
    re_scale = cfg["solver"].get("re_scale")
    nus = [float(re_scale) / r for r in regimes] if re_scale is not None else regimes
    data = np.stack([NavierStokes2D(sc, nu).simulate() for nu in nus])
    return data, regimes, sc.dt_out

def save(path, data: np.ndarray, regimes: Sequence[float], cfg: dict) -> None:
    sc = solver_config(cfg)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, data=data, regimes=np.asarray(regimes, dtype=float),
        dt=sc.dt_out, nx=sc.nx, ny=sc.ny, Lx=sc.Lx, Ly=sc.Ly,
        alpha=sc.alpha, forcing_amp=sc.forcing_amp, forcing_k=sc.forcing_k)

def load_dataset(path) -> Tuple[np.ndarray, np.ndarray, float, dict]:
    f = np.load(Path(path))
    grid = {"nx": int(f["nx"]), "ny": int(f["ny"]), "Lx": float(f["Lx"]),
            "Ly": float(f["Ly"]), "n_channels": 1}
    return f["data"], f["regimes"], float(f["dt"]), grid