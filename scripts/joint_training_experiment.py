#!/usr/bin/env python3
# Joint training of the parametric family Xi(c) = Xi0 + c Xi1 inside SINDy-SHRED, with STLS
# sparsity, then context inference and the four arms on 2D Navier-Stokes (main-table settings).
# Also sweeps the ridge on both slope matrices (Xi1, dW1) when fitting the families.
# Run from the repo root:
#   python scripts/joint_training_experiment.py                  # every main config x threshold, then merge + plot
#   python scripts/joint_training_experiment.py --configs X.yaml --threshold 0.025   # one job, writes a part file
#   python scripts/joint_training_experiment.py --merge          # parts -> one csv + one figure
#   python scripts/joint_training_experiment.py --data-only      # simulate the NS data and exit
#   python scripts/joint_training_experiment.py --time-epochs 5  # time a few epochs and exit
#   python scripts/joint_training_experiment.py --threshold 0 --horizons 1 25 50 100 200 400 550 \
#       --calibs 200 --joint-only --out joint_training_h550     # adaptation-only rerun from saved models

import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, dataset_path, resolve_device, set_seeds
from psindy_shred_tta import config as cfgmod, encoding, evaluation, navier_stokes
from psindy_shred_tta.tta import (ARMS, context_coordinate, decoder_features,
                                  fit_decoder_family, fit_dynamics_family,
                                  infer_context, library_size, run_arms, sindy_library)

MAIN = sorted((ROOT / "configs/navier_stokes/generated/main").glob("*.yaml"))
RIDGES = [1e-2, 1e-3, 1e-4, 1e-5]   # swept on both slope matrices, Xi1 and dW1
THRESHOLDS = [0.0, 0.025, 0.063]    # STLS threshold on Xi0, Xi1; 0 = no pruning, others = upstream E-SINDy levels
CALIBS = [50, 100, 200]             # calibration windows C
OUT_CSV = ROOT / "results" / "NS" / "joint_training_experiment.csv"
PARTS = ROOT / "results" / "NS" / "joint_training_parts"
OUT_FIG = ROOT / "figures" / "NS" / "joint_training_experiment.pdf"
HORIZONS, JOINT_ONLY = None, False
LABELS = {"no_adapt": "No adapt", "decoder_only": "Decoder only",
          "dynamics_only": "Dynamics only", "full": "Full"}
ARM_STYLE = {"no_adapt": ("#8c8c8c", "--"), "decoder_only": ("#e69f00", "-."),   # paper colors
             "dynamics_only": ("#56a0d3", ":"), "full": ("#009e73", "-")}
YTICKS = [0.002, 0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5]


class JointSHRED(torch.nn.Module):
    # same GRU + shallow decoder as SINDy-SHRED; one sparse Xi0 and Xi1 replace the E-SINDy ensemble
    def __init__(self, n_sensors, n_state, dz, n_lib):
        super().__init__()
        self.gru = torch.nn.GRU(n_sensors, dz, num_layers=2, batch_first=True)
        self.linear1 = torch.nn.Linear(dz, 350)
        self.linear2 = torch.nn.Linear(350, 400)
        self.linear3 = torch.nn.Linear(400, n_state)
        self.drop = torch.nn.Dropout(0.1)
        self.xi0 = torch.nn.Parameter(1e-3 * torch.randn(n_lib, dz))
        self.xi1 = torch.nn.Parameter(1e-3 * torch.randn(n_lib, dz))
        self.register_buffer("mask0", torch.ones(n_lib, dz))
        self.register_buffer("mask1", torch.ones(n_lib, dz))

    def gru_outputs(self, x, sindy=False):
        # same name as the upstream net, so encoding.encode works unchanged
        return self.gru(x)[1][-1]

    def forward(self, x):
        h = self.gru_outputs(x)
        y = torch.relu(self.drop(self.linear1(h)))
        y = torch.relu(self.drop(self.linear2(y)))
        return self.linear3(y), h

    def xi(self, c):
        return self.xi0 * self.mask0 + c * self.xi1 * self.mask1


class Model:
    # minimal stand-in for the SINDySHRED object read by the TTA code
    def __init__(self, net, scaler, poly):
        self._shred, self._scaler, self._poly_order = net, scaler, poly
        dz = net.xi0.shape[1]
        # identity latent normalization: the family stays in the GRU coordinates it was trained in
        self._latent_train_min, self._latent_train_max = -torch.ones(dz), torch.ones(dz)


def train(cfg, data, regimes, dt, sensors, c_of, device, threshold):
    lags, p, dz = cfg["model"]["lags"], cfg["model"]["poly_order"], cfg["model"]["latent_dim"]
    tr, bs = cfg["train"], cfg["train"]["batch_size"]
    n_tr = data.shape[1] - cfg["data"]["val_snapshots"] - cfg["data"]["test_snapshots"]
    src = [regimes.index(float(m)) for m in cfg["data"]["train_regimes"]]
    scaler = MinMaxScaler().fit(np.concatenate([data[i][:n_tr] for i in src]))

    # windows are built per regime, so no lag window or SINDy pair crosses a regime boundary
    chunks = []
    for i in src:
        xs = scaler.transform(data[i][:n_tr])
        x = np.stack([xs[t:t + lags, sensors] for t in range(n_tr - lags + 1)])
        y = xs[lags - 1:]
        for s in range(0, len(x), bs):
            if len(x[s:s + bs]) > 1:
                chunks.append((torch.tensor(x[s:s + bs], dtype=torch.float32, device=device),
                               torch.tensor(y[s:s + bs], dtype=torch.float32, device=device),
                               c_of(regimes[i])))

    net = JointSHRED(len(sensors), data.shape[2], dz, library_size(dz, p)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=tr["lr"], weight_decay=0.01)
    mse = torch.nn.functional.mse_loss
    for epoch in range(1, tr["num_epochs"] + 1):
        net.train()
        for k in torch.randperm(len(chunks)).tolist():
            xb, yb, c = chunks[k]
            out, h = net(xb)
            hs = h[:-1]
            for _ in range(3):  # three Euler substeps of dt/3, as in SINDy-SHRED
                hs = hs + dt / 3 * sindy_library(hs, p) @ net.xi(c)
            # reconstruction + parametric SINDy loss at the regime's own c + latent centering
            loss = mse(out, yb) + tr["sindy_regularization"] * mse(hs, h[1:]) + 0.1 * h.mean().abs()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1000)
            opt.step()
        # STLS at epochs 200/400/600 only, so the last block retrains the surviving terms
        if threshold > 0 and epoch % tr["thres_epoch"] == 0 and epoch < tr["num_epochs"]:
            with torch.no_grad():  # zero small terms of Xi0 and Xi1, and keep them zero
                net.mask0 *= (net.xi0.abs() > threshold).float()
                net.mask1 *= (net.xi1.abs() > threshold).float()
                net.xi0 *= net.mask0
                net.xi1 *= net.mask1
    return net.eval().cpu(), scaler


def adapt(cfg, model, data, regimes, dt, sensors, seed, threshold):
    lags, p, t = cfg["model"]["lags"], cfg["model"]["poly_order"], cfg["tta"]
    fam = cfg["family"]
    horizons = sorted(int(h) for h in cfg["eval"]["horizons"])
    sidx = torch.tensor(sensors, dtype=torch.long)
    enc = {mu: encoding.encode_regime(model, data[i], lags, sensors) for i, mu in enumerate(regimes)}

    source = [float(m) for m in cfg["data"]["train_regimes"]]
    coord = context_coordinate(source)
    c_src = coord.to_c(source)
    win = slice(int(fam["fit_lo"]), int(fam["fit_hi"]))
    z_src = [enc[m][0][win] for m in source]
    phi_src = [decoder_features(model, z) for z in z_src]
    x_src = [enc[m][2][win] for m in source]

    net = model._shred
    xi_joint = tuple((w * m).detach().double() for w, m in ((net.xi0, net.mask0), (net.xi1, net.mask1)))
    # joint: Xi0, Xi1 straight from training; ridge: post-hoc family refit with the Xi1 ridge swept
    families = [("joint", np.nan, xi_joint)] + ([] if JOINT_ONLY else [
        ("ridge", r, fit_dynamics_family(z_src, c_src, dt, p, fam["ridge_xi0"], r)) for r in RIDGES])

    rows = []
    for r_dw in RIDGES:
        dec = fit_decoder_family(model, phi_src, x_src, c_src, fam["ridge_dw0"], r_dw)
        for (kind, r_xi, (xi0, xi1)), calib in ((f, c) for f in families for c in CALIBS):
            for mu in (float(m) for m in cfg["data"]["test_regimes"]):
                z, x_true, xs = enc[mu]
                y = xs[:calib][:, sidx]
                res = infer_context(model, xi0, xi1, dec, z[0], y, sidx, dt, p,
                                    t["lambda_dyn"], t["lambda_dec"], coord.sigma_c, t["c_max"],
                                    t["bracket_grid"], t["lm_max_iter"], t["lm_mu0"], t["lm_fd_eps"])
                # no_adapt is the trained c = 0 member Xi0 for both family kinds
                arms = run_arms(model, xi_joint[0], res, dec, z[:calib], y, sidx, z[calib - 1],
                                horizons[-1], dt, p, t["lambda_dec"], coord.sigma_c)
                z_ref = z[calib - 1:calib + horizons[-1]]
                x_ref = x_true[calib - 1:calib + horizons[-1]]
                for arm in ARMS:
                    x_dec = model._scaler.inverse_transform(arms[arm]["x_pred"].numpy())
                    for h in horizons:
                        rows.append({
                            "seed": seed, "threshold": threshold, "calib": calib, "family": kind, "ridge_xi1": r_xi, "ridge_dw1": r_dw,
                            "mu": mu, "c_true": float(coord.to_c(mu)), "c_dyn": res.c_dyn,
                            "c_dec": res.c_dec, "arm": arm, "horizon": h,
                            "latent_rel": evaluation.relative_error(arms[arm]["z_pred"][1:h + 1], z_ref[1:h + 1]),
                            "decoded_rel": evaluation.relative_error(x_dec[1:h + 1], x_ref[1:h + 1]),
                            "n_active_xi0": int(net.mask0.sum()), "n_active_xi1": int(net.mask1.sum())})
    return rows


def plot(df, cfg):
    # paper horizon figure: median over (seed, test regime), shaded interquartile range, log y.
    # one panel: lowest threshold present (0 = no pruning), config C and lambda_W1, joint family
    keys = ["threshold", "calib", "family", "ridge_xi1", "ridge_dw1", "mu", "seed"]
    finite = df.groupby(keys, dropna=False).decoded_rel.transform(lambda v: np.isfinite(v).all())
    df = df[finite.astype(bool)]  # a seed that diverges in any arm is excluded for all four arms
    d = df[(df.family == "joint") & (df.threshold == df.threshold.min())
           & (df.calib == cfg["tta"]["calib_window"]) & np.isclose(df.ridge_dw1, cfg["family"]["ridge_dw1"])]
    q = (d.groupby(["arm", "horizon"]).decoded_rel
         .quantile([0.25, 0.5, 0.75], interpolation="lower").unstack())
    q.columns = ["q1", "line", "q3"]

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
                         "legend.fontsize": 7, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, ax = plt.subplots(figsize=(3.4, 2.6), constrained_layout=True)
    for arm, label in LABELS.items():
        c, (color, ls) = q.loc[arm], ARM_STYLE[arm]
        ax.fill_between(c.index, c.q1, c.q3, color=color, alpha=0.12, lw=0)
        ax.plot(c.index, c.line, ls=ls, color=color, lw=1.6, marker="o", ms=3.5, label=label)
    lo, hi = 0.85 * q.q1.min(), 2.6 * q.q3.max()  # headroom keeps the legend off the curves
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    # labelled ticks inside the range instead of a single decade label
    ax.yaxis.set_major_locator(mticker.FixedLocator([t for t in YTICKS if lo <= t <= hi]))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("Forecast horizon (steps)")
    ax.set_ylabel("Relative error (decoded)")
    ax.set_title("Reconstruction error vs horizon")
    ax.legend(loc="upper left", ncol=2, frameon=True, columnspacing=1.0, handlelength=2.2)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight")


def run_job(path, threshold, time_epochs=None):
    cfg = cfgmod.load_resolved(path)
    if HORIZONS:  # evaluation-only override; the train hash, and so the saved model, is unchanged
        cfg["eval"]["horizons"] = HORIZONS
    seed = int(cfg["seed"])
    set_seeds(seed)
    device = resolve_device(cfg["device"])

    # same solver and dataset hash as the NS pipeline; simulated once if missing
    dpath = ROOT / dataset_path(cfg)
    if not dpath.exists():
        data, regimes, _ = navier_stokes.generate(cfg)
        navier_stokes.save(dpath, data, regimes, cfg)
    if threshold is None:
        return print(f"data ready -> {dpath}")
    data, regimes, dt, _ = navier_stokes.load_dataset(dpath)
    regimes = [float(r) for r in regimes]
    sensors = np.asarray(cfg["derived"]["sensor_locations"])
    coord = context_coordinate([float(m) for m in cfg["data"]["train_regimes"]])
    c_of = lambda mu: float(coord.to_c(mu))

    if time_epochs:  # timing probe: a few epochs, projected to the full run, nothing saved
        t0 = time.time()
        cfg["train"]["num_epochs"] = time_epochs
        train(cfg, data, regimes, dt, sensors, c_of, device, threshold)
        per = (time.time() - t0) / time_epochs
        return print(f"{per:.2f} s/epoch on {device} -> about {per * 800 / 60:.0f} min for 800 epochs")

    # trained model cached by train hash and threshold, so reruns only redo the adaptation
    ckpt = ROOT / "checkpoints" / "NS" / f"joint_{cfg['derived']['train_hash']}_s{seed:02d}_t{threshold:g}.pt"
    if ckpt.exists():
        net, scaler = torch.load(ckpt, weights_only=False)
    else:
        net, scaler = train(cfg, data, regimes, dt, sensors, c_of, device, threshold)
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save((net, scaler), ckpt)

    rows = adapt(cfg, Model(net, scaler, int(cfg["model"]["poly_order"])),
                 data, regimes, dt, sensors, seed, threshold)
    PARTS.mkdir(parents=True, exist_ok=True)
    part = PARTS / f"s{seed:02d}_t{threshold:g}.csv"
    pd.DataFrame(rows).to_csv(part, index=False)
    print(f"seed {seed}, threshold {threshold:g} done -> {part}", flush=True)


def merge():
    parts = sorted(PARTS.glob("*.csv"))
    if parts:
        df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        df.to_csv(OUT_CSV, index=False)
    else:  # parts already deleted: redraw from the merged csv
        df = pd.read_csv(OUT_CSV)
    plot(df, cfgmod.load_resolved(MAIN[0]))
    print(f"{len(parts)} parts -> {OUT_CSV}\nfigure -> {OUT_FIG}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=[str(p) for p in MAIN])
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--data-only", action="store_true")
    ap.add_argument("--time-epochs", type=int, default=None)
    ap.add_argument("--horizons", type=int, nargs="+", default=None)
    ap.add_argument("--calibs", type=int, nargs="+", default=None)
    ap.add_argument("--joint-only", action="store_true")
    ap.add_argument("--out", default="joint_training_experiment")
    args = ap.parse_args()

    # optional overrides: horizons, calibration windows, joint family only, and output names
    global HORIZONS, CALIBS, JOINT_ONLY, OUT_CSV, OUT_FIG, PARTS
    HORIZONS, JOINT_ONLY = args.horizons, args.joint_only
    CALIBS = args.calibs or CALIBS
    OUT_CSV = ROOT / "results" / "NS" / f"{args.out}.csv"
    OUT_FIG = ROOT / "figures" / "NS" / f"{args.out}.pdf"
    PARTS = ROOT / "results" / "NS" / ("joint_training_parts" if args.out == "joint_training_experiment"
                                else f"{args.out}_parts")

    if args.merge:
        return merge()
    if args.data_only:
        return run_job(args.configs[0], None)
    if args.time_epochs:
        return run_job(args.configs[0], THRESHOLDS[-1], args.time_epochs)
    for path in args.configs:
        for th in ([args.threshold] if args.threshold is not None else THRESHOLDS):
            run_job(path, th)
    if args.threshold is None:
        merge()


if __name__ == "__main__":
    main()
