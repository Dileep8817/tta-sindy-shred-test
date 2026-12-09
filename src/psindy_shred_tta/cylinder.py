# RealPDEBench cylinder wake, real PIV vorticity. One parameter: Re

import argparse
import re
from pathlib import Path

import numpy as np

REPO_ID = "AI4Science-WestlakeU/RealPDEBench"
SCENARIO = "cylinder"
FRAME_DT = 5e-3  # fallback if a row has no time array (PIV at 200 Hz)

def download(cache="realpde_raw"):
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=REPO_ID, repo_type="dataset", local_dir=str(cache),
                      allow_patterns=[f"{SCENARIO}/hf_dataset/real/**", f"{SCENARIO}/*.json"])

def open_real(cache="realpde_raw"):
    from datasets import load_from_disk
    root = Path(cache) / SCENARIO / "hf_dataset" / "real"
    if not root.exists():
        download(cache)
    return load_from_disk(str(root))

def params_of(sim_id):
    # "4406.h5" -> 4406.0
    vals = re.findall(r"\d+(?:\.\d+)?", str(sim_id).replace(".h5", ""))
    return float(vals[0]) if vals else None

def available(ds):
    out = {}
    for i, sid in enumerate(ds["sim_id"]):
        key = params_of(sid)
        if key is not None:
            out.setdefault(key, []).append(i)
    return dict(sorted(out.items()))

def _array(buf, dtype=np.float32):
    if isinstance(buf, (bytes, bytearray)):
        return np.frombuffer(buf, dtype=dtype)
    return np.asarray(buf, dtype=dtype)

def _vorticity(row, T, H, W):
    # stored vo if present; controlled_cylinder has none, so dv/dx - du/dy on the x, y grid (float64)
    if row["vo"] is not None:
        return _array(row["vo"]).reshape(T, H, W)
    x, y = (_array(row[k], np.float64).reshape(H, W) for k in ("x", "y"))
    u, v = (_array(row[k]).reshape(T, H, W) for k in ("u", "v"))
    return np.gradient(v, x[0], axis=2) - np.gradient(u, y[:, 0], axis=1)

def _field(row, T, H, W, field):
    return _vorticity(row, T, H, W) if field == "vo" else _array(row[field]).reshape(T, H, W)

def _frame_dt(row, T):
    try:
        t = _array(row["t"], np.float64)  # t is stored as float64
    except (KeyError, TypeError, ValueError):
        return FRAME_DT
    return float(t[-1] - t[0]) / (T - 1) if len(t) == T else FRAME_DT

def extract(regimes, out, cache="realpde_raw", n_snapshots=990, stride=4, t0=0, field="vo"):
    ds = open_real(cache)
    idx = available(ds)
    keys = [float(r) for r in regimes]
    data, sim_ids, nan_frac, dts = [], [], [], []
    for key in keys:
        match = [k for k in idx if np.isclose(k, key, rtol=1e-3)]
        if not match:
            raise SystemExit(f"Re={key:g} not in {SCENARIO}")
        row = ds[idx[match[0]][0]]
        T, H, W = int(row["shape_t"]), int(row["shape_h"]), int(row["shape_w"])
        vo = _field(row, T, H, W, field)[t0:t0 + stride * n_snapshots:stride]
        if vo.shape[0] < n_snapshots:
            raise SystemExit(f"{key}: only {vo.shape[0]} frames at stride {stride}")
        nan_frac.append(float(np.isnan(vo).mean()))
        data.append(np.nan_to_num(vo, nan=0.0).reshape(n_snapshots, H * W))
        sim_ids.append(str(row["sim_id"]))
        dts.append(_frame_dt(row, T))
    regimes = np.asarray(keys, dtype=float)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, data=np.stack(data).astype(np.float32), regimes=regimes,
             dt=float(np.median(dts)) * stride, stride=stride, H=H, W=W,
             sim_ids=np.asarray(sim_ids), nan_frac=np.asarray(nan_frac))
    return Path(out)

def load(path):
    d = np.load(path)
    H, W = int(d["H"]), int(d["W"])
    grid = {"H": H, "W": W, "nx": W, "ny": H, "n_state": H * W, "n_channels": 1}
    return d["data"], d["regimes"], grid, float(d["dt"])

def get_regime(D, R, mu):
    i = np.flatnonzero(np.isclose(np.asarray(R, dtype=float).ravel(), float(mu)))
    if len(i) != 1:
        raise ValueError(f"regime {mu} not unique")
    return D[i[0]]

def regime_token(mu):
    # 4031.0 -> "Re4031"
    return f"Re{float(mu):g}".replace(".", "p")

def shedding_frequency(x, dt):
    # dominant frequency from the phase of the leading POD pair
    u, s, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
    phase = np.unwrap(np.angle(u[:, 0] * s[0] + 1j * u[:, 1] * s[1]))
    return abs(np.polyfit(np.arange(len(phase)) * dt, phase, 1)[0]) / (2 * np.pi)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["list", "extract"])
    p.add_argument("--regimes", type=float, nargs="+")
    p.add_argument("--out", default="Data/cylinder_real.npz")
    p.add_argument("--cache", default="realpde_raw")
    p.add_argument("--n-snapshots", type=int, default=990)
    p.add_argument("--stride", type=int, default=4)
    a = p.parse_args()
    if a.cmd == "list":
        for k, rows in available(open_real(a.cache)).items():
            print(k, len(rows))
    else:
        print("wrote", extract(a.regimes, a.out, a.cache, a.n_snapshots, a.stride))
