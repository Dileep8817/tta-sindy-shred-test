# RealPDEBench controlled cylinder, real PIV vorticity. Two parameters: Re and forcing frequency f (Hz).

import argparse
import re
from pathlib import Path

import numpy as np

from .cylinder import REPO_ID, _field, _frame_dt, load

SCENARIO = "controlled_cylinder"
RE = [1781, 2625, 3562, 4406, 5343, 6281, 7125, 8062, 9000, 9843]
F = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
MISSING = [(1781, 1.4), (5343, 1.1), (7125, 1.0), (9843, 1.4)]  # not in the real branch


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
    # "4406_0.7.h5" -> (4406.0, 0.7)
    vals = re.findall(r"\d+(?:\.\d+)?", str(sim_id).replace(".h5", ""))
    return (float(vals[0]), float(vals[1])) if len(vals) >= 2 else None


def available(ds):
    out = {}
    for i, sid in enumerate(ds["sim_id"]):
        key = params_of(sid)
        if key is not None:
            out.setdefault(key, []).append(i)
    return dict(sorted(out.items()))


def grid(re_values=RE, f_values=F):
    miss = {(float(r), round(float(f), 1)) for r, f in MISSING}
    return [(float(r), float(f)) for r in re_values for f in f_values
            if (float(r), round(float(f), 1)) not in miss]


def extract(regimes, out, cache="realpde_raw", n_snapshots=990, stride=4, t0=0, field="vo"):
    ds = open_real(cache)
    idx = available(ds)
    keys = [(float(r), float(f)) for r, f in regimes]
    data, sim_ids, nan_frac, dts = [], [], [], []
    for key in keys:
        match = [k for k in idx if np.allclose(k, key, rtol=1e-3)]
        if not match:
            raise SystemExit(f"{key} not in {SCENARIO}")
        row = ds[idx[match[0]][0]]
        T, H, W = int(row["shape_t"]), int(row["shape_h"]), int(row["shape_w"])
        vo = _field(row, T, H, W, field)[t0:t0 + stride * n_snapshots:stride]
        if vo.shape[0] < n_snapshots:
            raise SystemExit(f"{key}: only {vo.shape[0]} frames at stride {stride}")
        nan_frac.append(float(np.isnan(vo).mean()))
        data.append(np.nan_to_num(vo, nan=0.0).reshape(n_snapshots, H * W))
        sim_ids.append(str(row["sim_id"]))
        dts.append(_frame_dt(row, T))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, data=np.stack(data).astype(np.float32), regimes=np.asarray(keys),
             dt=float(np.median(dts)) * stride, stride=stride, H=H, W=W,
             sim_ids=np.asarray(sim_ids), nan_frac=np.asarray(nan_frac))
    return Path(out)


def get_regime(D, R, mu):
    i = np.flatnonzero(np.all(np.isclose(np.asarray(R, dtype=float), np.asarray(mu, dtype=float)), axis=1))
    if len(i) != 1:
        raise ValueError(f"regime {mu} not unique")
    return D[i[0]]


def regime_token(mu):
    # (4406.0, 0.7) -> "Re4406_f0p7"
    return f"Re{float(mu[0]):g}_f{float(mu[1]):g}".replace(".", "p")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["list", "extract"])
    p.add_argument("--out", default="Data/controlled_cylinder_real.npz")
    p.add_argument("--cache", default="realpde_raw")
    p.add_argument("--n-snapshots", type=int, default=990)
    p.add_argument("--stride", type=int, default=4)
    a = p.parse_args()
    if a.cmd == "list":
        for k, rows in available(open_real(a.cache)).items():
            print(k, len(rows))
    else:
        print("wrote", extract(grid(), a.out, a.cache, a.n_snapshots, a.stride))
