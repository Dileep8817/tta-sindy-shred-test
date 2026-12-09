#!/usr/bin/env python3
# Joint training of the parametric family on the real PIV wakes (RealPDEBench), streamwise velocity u.
# Same method as joint_training_experiment.py (tau = 0), on the velocity_u settings of the real-world runs:
#   cylinder:            Xi(c) = Xi0 + c Xi1                 (c from Re)
#   controlled_cylinder: Xi(c) = Xi0 + c_Re Xi_Re + c_f Xi_f (c from Re, f)
# Decoder family dW(c) fit after training for each lambda_W1 in RIDGES; every C in the config is evaluated.
# Run from the repo root:
#   python scripts/realworld_joint_training.py --system cylinder --extract            # u field -> Data/*_u.npz
#   python scripts/realworld_joint_training.py --system cylinder --time-epochs 3      # s/epoch, nothing saved
#   python scripts/realworld_joint_training.py --system cylinder --seed 0             # train + adapt -> part csv
#   python scripts/realworld_joint_training.py --system cylinder --merge              # parts -> one csv + figure

import argparse
import itertools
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
import yaml
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from psindy_shred_tta import controlled_cylinder, cylinder, encoding, evaluation
from psindy_shred_tta.tta import (decoder_access, deploy, families, infer_context, fit_decoder_context,
                                  library_size, rollout, sindy_library)

RIDGES = [1e-2, 1e-3]   # lambda_W1 swept on the decoder slope; 1e-2 is the config value
ARMS = ["no_adapt", "decoder_only", "dynamics_only", "full"]
LABELS = {"no_adapt": "No adapt", "decoder_only": "Decoder only",
          "dynamics_only": "Dynamics only", "full": "Full"}
ARM_STYLE = {"no_adapt": ("#8c8c8c", "--"), "decoder_only": ("#e69f00", "-."),   # paper colors
             "dynamics_only": ("#56a0d3", ":"), "full": ("#009e73", "-")}
YTICKS = [0.002, 0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0]
MOD = {"cylinder": cylinder, "controlled_cylinder": controlled_cylinder}


def load_cfg(system):
    # base.yaml <- systems/<system>.yaml <- sweeps/velocity_u.yaml overrides (u field, Data/*_u.npz)
    d = ROOT / "configs" / system
    cfg = yaml.safe_load((d / "base.yaml").read_text())
    for k, v in yaml.safe_load((d / "systems" / f"{system}.yaml").read_text()).items():
        cfg[k].update(v)
    for k, v in yaml.safe_load((d / "sweeps" / "velocity_u.yaml").read_text())["override"].items():
        a, b = k.split(".")
        cfg[a][b] = v
    return cfg


class JointSHRED(torch.nn.Module):
    # same GRU + shallow decoder as SINDy-SHRED; xis[0] = Xi0, xis[k] = slope on context axis k
    def __init__(self, n_sensors, n_state, dz, n_lib, n_ctx):
        super().__init__()
        self.gru = torch.nn.GRU(n_sensors, dz, num_layers=2, batch_first=True)
        self.linear1 = torch.nn.Linear(dz, 350)
        self.linear2 = torch.nn.Linear(350, 400)
        self.linear3 = torch.nn.Linear(400, n_state)
        self.drop = torch.nn.Dropout(0.1)
        self.xis = torch.nn.Parameter(1e-3 * torch.randn(n_ctx + 1, n_lib, dz))

    def gru_outputs(self, x, sindy=False):
        # same name as the upstream net, so encoding.encode works unchanged
        return self.gru(x)[1][-1]

    def forward(self, x):
        h = self.gru_outputs(x)
        y = torch.relu(self.drop(self.linear1(h)))
        y = torch.relu(self.drop(self.linear2(y)))
        return self.linear3(y), h

    def xi(self, c):
        return self.xis[0] + torch.tensordot(c, self.xis[1:], 1)


class Model:
    # minimal stand-in for the SINDySHRED object read by the TTA code
    def __init__(self, net, scaler, poly):
        self._shred, self._scaler, self._poly_order = net, scaler, poly
        dz = net.xis.shape[2]
        # identity latent normalization: the family stays in the GRU coordinates it was trained in
        self._latent_train_min, self._latent_train_max = -torch.ones(dz), torch.ones(dz)


def train(cfg, data, regimes, get, dt, sensors, c_of, device, n_epochs):
    lags, p, dz = cfg["model"]["lags"], cfg["model"]["poly_order"], cfg["model"]["latent_dim"]
    tr, bs = cfg["train"], cfg["train"]["batch_size"]
    n_tr = data.shape[1] - cfg["data"]["val_snapshots"] - cfg["data"]["test_snapshots"]
    src = cfg["data"]["train_regimes"]
    scaler = MinMaxScaler().fit(np.concatenate([get(data, regimes, mu)[:n_tr] for mu in src]))

    # windows are built per regime, so no lag window or SINDy pair crosses a regime boundary
    chunks = []
    for mu in src:
        xs = scaler.transform(get(data, regimes, mu)[:n_tr])
        x = np.stack([xs[t:t + lags, sensors] for t in range(n_tr - lags + 1)])
        y = xs[lags - 1:]
        c = torch.tensor(c_of(mu), dtype=torch.float32, device=device)
        for s in range(0, len(x), bs):
            if len(x[s:s + bs]) > 1:
                chunks.append((torch.tensor(x[s:s + bs], dtype=torch.float32, device=device),
                               torch.tensor(y[s:s + bs], dtype=torch.float32, device=device), c))

    net = JointSHRED(len(sensors), data.shape[2], dz, library_size(dz, p), len(c_of(src[0]))).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=tr["lr"], weight_decay=0.01)
    mse = torch.nn.functional.mse_loss
    for epoch in range(1, n_epochs + 1):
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
        if epoch % 100 == 0:
            print(f"epoch {epoch} loss {float(loss):.3e}", flush=True)
    return net.eval().cpu(), scaler


def decoder_families(model, cfg, data, regimes, get, sensors, c_of):
    # dW(c) = dW0 + sum_k c_k dW_k on the source regimes, one solve per lambda_W1
    lags, fam = cfg["model"]["lags"], cfg["family"]
    win = slice(int(fam["fit_lo"]), int(fam["fit_hi"]))
    w, b = decoder_access.output_layer(model)
    G = rhs = scale = None
    n = 0
    for mu in cfg["data"]["train_regimes"]:
        z, _, xs = encoding.encode_regime(model, get(data, regimes, mu), lags, sensors)
        phi = decoder_access.decoder_features(model, z[win])
        scale = scale or float(phi.pow(2).mean().sqrt())
        pa = torch.cat([phi, scale * torch.ones(len(phi), 1, dtype=torch.float64)], 1)
        X = torch.cat([pa] + [float(ck) * pa for ck in c_of(mu)], 1)
        r = xs[win] - (phi @ w.T + b)
        G, rhs = (X.T @ X, X.T @ r) if G is None else (G + X.T @ X, rhs + X.T @ r)
        n += len(X)
    na, K = pa.shape[1], X.shape[1] // pa.shape[1] - 1
    out = {}
    for r_dw in RIDGES:
        pen = torch.tensor([fam["ridge_dw0"]] * na + [r_dw] * (K * na), dtype=torch.float64)
        e = torch.linalg.solve(G + n * torch.diag(pen), rhs).reshape(K + 1, na, -1).transpose(1, 2)
        out[r_dw] = (e[:, :, :-1].contiguous(), (e[:, :, -1] * scale).contiguous())
    return out


def infer_2d(model, xis, dws, dbs, z0, y, sidx, dt, p, t):
    # controlled cylinder: Stage 1 grid over (c_Re, c_f) + Levenberg-Marquardt, Stage 2 closed-form ridge,
    # as in the velocity_u run (sigma_c = 1 per axis)
    w, b = decoder_access.output_layer(model)
    ws, bs = (w + dws[0])[sidx], (b + dbs[0])[sidx]
    xi_at = lambda c: xis[0] + torch.tensordot(torch.as_tensor(c, dtype=torch.float64), xis[1:], 1)
    steps, prior, eps, bound = len(y) - 1, t["lambda_dyn"], t["lm_fd_eps"], abs(t["c_max"])

    def resid(c):
        z = rollout(z0, xi_at(c), steps, dt, p)
        return (y - decoder_access.decoder_features(model, z) @ ws.T - bs).reshape(-1)

    def loss(c):
        r = resid(c)
        return float(r @ r) + prior * float(c @ c)

    g = np.linspace(-bound, bound, t["bracket_grid"])
    cand = np.array(list(itertools.product(g, repeat=2)))
    grid_loss = []
    for i in range(0, len(cand), 64):  # grid rolled out 64 candidates at a time
        cb = torch.as_tensor(cand[i:i + 64])
        xb = xis[0] + torch.einsum("bk,kld->bld", cb, xis[1:])
        zb = [z0.to(torch.float64).expand(len(cb), -1)]
        for _ in range(steps):
            zb.append(zb[-1] + dt * torch.einsum("bl,bld->bd", sindy_library(zb[-1], p), xb))
        zb = torch.stack(zb, 1)
        phi = decoder_access.decoder_features(model, zb.reshape(-1, zb.shape[-1]))
        r = y - (phi @ ws.T + bs).reshape(len(cb), steps + 1, -1)
        grid_loss.append(r.pow(2).sum((1, 2)).numpy() + prior * (cb ** 2).sum(1).numpy())
    grid_loss = np.concatenate(grid_loss)
    c = cand[int(np.argmin(np.where(np.isfinite(grid_loss), grid_loss, np.inf)))].copy()
    best, mu_lm = loss(c), t["lm_mu0"]
    for _ in range(t["lm_max_iter"]):
        r = resid(c)
        J = torch.stack([(resid(c + e) - resid(c - e)) / (2 * eps) for e in np.eye(2) * eps], 1)
        grad, H = (J.T @ r).numpy() + prior * c, (J.T @ J).numpy() + prior * np.eye(2)
        for _ in range(25):
            c_try = np.clip(c - np.linalg.solve(H + mu_lm * np.eye(2), grad), -bound, bound)
            l_try = loss(c_try)
            if l_try < best:
                step, c, best, mu_lm = c_try - c, c_try, l_try, max(mu_lm / 10, 1e-12)
                break
            mu_lm = min(mu_lm * 10, 1e10)
        else:
            break
        if np.linalg.norm(step) < 1e-10 * (1 + np.linalg.norm(c)):
            break

    def stage2(z_hat):
        phi = decoder_access.decoder_features(model, z_hat)
        y_t = (y - phi @ ws.T - bs).reshape(-1)
        A = torch.stack([(phi @ dws[k + 1][sidx].T + dbs[k + 1][sidx]).reshape(-1) for k in range(2)], 1)
        cd = torch.linalg.solve(A.T @ A + t["lambda_dec"] * torch.eye(2, dtype=torch.float64), A.T @ y_t)
        return cd.numpy(), dws[0] + torch.tensordot(cd, dws[1:], 1), dbs[0] + torch.tensordot(cd, dbs[1:], 1)

    xi = xi_at(c)
    c_dec, dw, db = stage2(rollout(z0, xi, steps, dt, p))
    return c, c_dec, xi, dw, db, stage2(rollout(z0, xis[0], steps, dt, p))


def adapt(cfg, model, data, regimes, get, dt, sensors, c_of, seed):
    lags, p, t = cfg["model"]["lags"], cfg["model"]["poly_order"], cfg["tta"]
    horizons = sorted(int(h) for h in cfg["eval"]["horizons"])
    sidx = torch.tensor(sensors, dtype=torch.long)
    xis = model._shred.xis.detach().double()
    fams = decoder_families(model, cfg, data, regimes, get, sensors, c_of)
    two = xis.shape[0] == 3
    coord = None if two else families.context_coordinate([float(m) for m in cfg["data"]["train_regimes"]])

    rows = []
    for mu in cfg["data"]["test_regimes"]:
        z, x_true, xs = encoding.encode_regime(model, get(data, regimes, mu), lags, sensors)
        for calib in cfg["tta"]["calib_window"]:
            hs = [h for h in horizons if h <= len(z) - calib]   # forecast from row calib - 1
            y = xs[:calib][:, sidx]
            for r_dw, (dws, dbs) in fams.items():
                if two:
                    c_dyn, c_dec, xi, dw, db, (_, dw0, db0) = infer_2d(model, xis, dws, dbs, z[0], y, sidx, dt, p, t)
                else:
                    dec = families.DecoderFamily(dw0=dws[0], dw1=dws[1], db0=dbs[0], db1=dbs[1])
                    res = infer_context(model, xis[0], xis[1], dec, z[0], y, sidx, dt, p, t["lambda_dyn"],
                                        t["lambda_dec"], coord.sigma_c, t["c_max"], t["bracket_grid"],
                                        t["lm_max_iter"], t["lm_mu0"], t["lm_fd_eps"])
                    c_dyn, c_dec, xi, dw, db = [res.c_dyn], [res.c_dec], res.xi, res.delta_w, res.delta_b
                    _, dw0, db0 = fit_decoder_context(model, dec, rollout(z[0], xis[0], calib - 1, dt, p),
                                                      y, sidx, t["lambda_dec"], coord.sigma_c)
                # no_adapt is the trained c = 0 member Xi0
                spec = {"no_adapt": (xis[0], None, None), "decoder_only": (xis[0], dw0, db0),
                        "dynamics_only": (xi, None, None), "full": (xi, dw, db)}
                z_ref, x_ref = z[calib - 1:calib + hs[-1]], x_true[calib - 1:calib + hs[-1]]
                for arm, (xi_a, dw_a, db_a) in spec.items():
                    z_pred, x_pred = deploy(model, z[calib - 1], xi_a, hs[-1], dt, p, dw_a, db_a)
                    x_np = x_pred.numpy()
                    x_np[~np.isfinite(x_np)] = np.nan   # a diverged rollout gives inf; the scaler only accepts NaN
                    x_dec = model._scaler.inverse_transform(x_np)
                    for h in hs:
                        rows.append({
                            "seed": seed, "calib": calib, "ridge_dw1": r_dw, "mu": str(mu),
                            "c_true": str(np.round(c_of(mu), 4).tolist()), "c_dyn": str(np.round(c_dyn, 4).tolist()),
                            "c_dec": str(np.round(c_dec, 4).tolist()), "arm": arm, "horizon": h,
                            "latent_rel": evaluation.relative_error(z_pred[1:h + 1], z_ref[1:h + 1]),
                            "decoded_rel": evaluation.relative_error(x_dec[1:h + 1], x_ref[1:h + 1])})
        print(f"mu {mu} done", flush=True)
    return rows


def plot(df, system, out):
    # paper horizon figure at C = 200 and lambda_W1 = 1e-2: median over (seed, test regime), IQR band, log y
    d = df[(df.calib == 200) & np.isclose(df.ridge_dw1, RIDGES[0])]
    finite = d.groupby(["seed", "mu"]).decoded_rel.transform(lambda v: np.isfinite(v).all())
    d = d[finite.astype(bool)]  # a (seed, regime) that diverges in any arm is excluded for all four arms
    q = d.groupby(["arm", "horizon"]).decoded_rel.quantile([0.25, 0.5, 0.75], interpolation="lower").unstack()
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
    ax.yaxis.set_major_locator(mticker.FixedLocator([t for t in YTICKS if lo <= t <= hi]))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("Forecast horizon (steps)")
    ax.set_ylabel("Relative error (decoded)")
    ax.set_title(system.replace("_", " ").capitalize())
    ax.legend(loc="upper left", ncol=2, frameon=True, columnspacing=1.0, handlelength=2.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=list(MOD), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--time-epochs", type=int, default=None)
    args = ap.parse_args()
    cfg, mod = load_cfg(args.system), MOD[args.system]
    parts = ROOT / "results" / args.system / "joint_parts"
    if args.merge:
        df = pd.concat([pd.read_csv(f) for f in sorted(parts.glob("*.csv"))], ignore_index=True)
        df.to_csv(ROOT / "results" / args.system / "joint_velocity_u.csv", index=False)
        return plot(df, args.system, ROOT / "figures" / args.system / "joint_velocity_u_C200.pdf")
    dpath = ROOT / cfg["data"]["file"]
    if args.extract:
        if not dpath.exists():
            mod.extract(cfg["data"]["regimes"], dpath, str(ROOT / "realpde_raw"), cfg["real"]["n_snapshots"],
                        cfg["real"]["stride"], field=cfg["real"]["field"])
        return print(f"data ready -> {dpath}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data, regimes, _, dt = mod.load(dpath)
    if args.system == "controlled_cylinder":
        cfg["data"] = {**cfg["data"], **{k: [tuple(map(float, r)) for r in cfg["data"][k]]
                                         for k in ("train_regimes", "test_regimes")}}
    # same sensors as the velocity_u runs: the seed's draw from the live pixels
    live = np.flatnonzero((data.max(1) != data.min(1)).all(0))
    sensors = np.sort(np.random.default_rng(args.seed).choice(live, cfg["sensors"]["num"], replace=False))
    src = np.asarray(cfg["data"]["train_regimes"], dtype=float).reshape(len(cfg["data"]["train_regimes"]), -1)
    mean, std = src.mean(0), src.std(0, ddof=1)
    c_of = lambda mu: np.atleast_1d((np.asarray(mu, dtype=float) - mean) / std)

    if args.time_epochs:  # timing probe: a few epochs, projected to the full run, nothing saved
        t0 = time.time()
        train(cfg, data, regimes, mod.get_regime, dt, sensors, c_of, device, args.time_epochs)
        per = (time.time() - t0) / args.time_epochs
        return print(f"{args.system} s{args.seed}: {per:.2f} s/epoch -> about "
                     f"{per * cfg['train']['num_epochs'] / 60:.0f} min for {cfg['train']['num_epochs']} epochs")

    ckpt = ROOT / "checkpoints" / args.system / f"joint_s{args.seed}.pt"
    if ckpt.exists():
        net, scaler = torch.load(ckpt, weights_only=False)
    else:
        net, scaler = train(cfg, data, regimes, mod.get_regime, dt, sensors, c_of, device, cfg["train"]["num_epochs"])
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save((net, scaler), ckpt)
    model = Model(net, scaler, cfg["model"]["poly_order"])
    rows = adapt(cfg, model, data, regimes, mod.get_regime, dt, sensors, c_of, args.seed)
    parts.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(parts / f"s{args.seed}.csv", index=False)
    print(f"seed {args.seed} done -> {parts / f's{args.seed}.csv'}")


if __name__ == "__main__":
    main()
