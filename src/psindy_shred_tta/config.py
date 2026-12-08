# Layered YAML configuration: load, validate, hash.

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

from .sensors import place

def _merge(base: dict, over: dict, path: str = "") -> dict:
    out = copy.deepcopy(base)
    for key, value in over.items():
        where = f"{path}.{key}" if path else key
        if key not in out:
            raise KeyError(f"unknown config key: {where}")
        if isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _merge(out[key], value, where)
        else:
            out[key] = value
    return out


def set_dotted(cfg: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    node = cfg
    for part in parts[:-1]:
        if part not in node:
            raise KeyError(f"unknown config key: {key}")
        node = node[part]
    if parts[-1] not in node:
        raise KeyError(f"unknown config key: {key}")
    node[parts[-1]] = value


def load(base_path, system_path=None, overrides: Dict[str, Any] = None) -> dict:
    cfg = yaml.safe_load(Path(base_path).read_text())
    cfg.setdefault("solver", {})
    if system_path is not None:
        system = yaml.safe_load(Path(system_path).read_text())
        cfg["solver"] = system.get("solver", {})
        cfg = _merge(cfg, {k: v for k, v in system.items() if k != "solver"})
    for key, value in (overrides or {}).items():
        set_dotted(cfg, key, value)
    derive(cfg)
    validate(cfg)
    return cfg


def load_resolved(path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    stored = cfg.get("derived", {}).get("config_hash")
    derive(cfg)
    if stored is not None and stored != cfg["derived"]["config_hash"]:
        raise ValueError(
            f"{path} was edited after expansion: stored hash {stored} but "
            f"contents hash to {cfg['derived']['config_hash']}. Re-run expand_sweep.py.")
    validate(cfg)
    return cfg


def derive(cfg: dict) -> None:
    s = cfg["solver"]
    cfg["derived"] = {
        "dt_out": float(s["dt"]) * int(s["save_every"]),
        "state_dim": int(s["nx"]) * int(s["ny"]) * len(s["channels"]),
        "n_channels": len(s["channels"]),
        "sensor_locations": place(
            int(s["nx"]), int(s["ny"]), int(cfg["sensors"]["num"]),
            cfg["sensors"]["placement"], int(cfg["sensors"]["seed"])).tolist(),
    }
    cfg["derived"]["config_hash"] = _hash(cfg)
    cfg["derived"]["train_hash"] = _train_hash(cfg)


def context_bounds(cfg: dict) -> float:
    mus = np.asarray(cfg["data"]["train_regimes"], dtype=float)
    tests = np.asarray(cfg["data"]["test_regimes"], dtype=float)
    return float(np.max(np.abs((tests - mus.mean()) / mus.std(ddof=1))))


def validate(cfg: dict) -> None:
    d, s = cfg["data"], cfg["solver"]

    train = set(map(float, d["train_regimes"]))
    test = set(map(float, d["test_regimes"]))
    if train & test:
        raise ValueError(f"source and test regimes overlap: {sorted(train & test)}")
    known = set(map(float, d["regimes"]))
    missing = (train | test) - known
    if missing:
        raise ValueError(f"regimes not in the simulated list: {sorted(missing)}")
    if len(train) < 3:
        raise ValueError("at least three source regimes are required")

    c_needed = context_bounds(cfg)
    if cfg["tta"]["c_max"] < c_needed:
        raise ValueError(
            f"c_max={cfg['tta']['c_max']} is below max|c_true|={c_needed:.4f}")

    rows = int(s["n_snapshots"]) - int(cfg["model"]["lags"])
    need = int(cfg["tta"]["calib_window"]) + int(max(cfg["eval"]["horizons"]))
    if need > rows:
        raise ValueError(
            f"calib_window + max(horizons) = {need} exceeds available rows {rows}")

    fit_hi = cfg["family"]["fit_hi"]
    if fit_hi is not None and int(fit_hi) > rows:
        raise ValueError(f"family.fit_hi={fit_hi} exceeds available rows {rows}")
    if int(cfg["family"]["fit_lo"]) >= (int(fit_hi) if fit_hi else rows):
        raise ValueError("family.fit_lo must be below family.fit_hi")

    if cfg["device"] not in ("cuda", "cpu", "mps"):
        raise ValueError(f"device must be cuda, cpu or mps, got {cfg['device']}")
    if cfg["sensors"]["placement"] not in ("random", "linspace"):
        raise ValueError(f"unknown placement: {cfg['sensors']['placement']}")
    if not 1 <= int(cfg["model"]["poly_order"]) <= 5:
        raise ValueError("poly_order must be between 1 and 5")


def _hash(cfg: dict) -> str:
    clean = copy.deepcopy(cfg)
    clean.get("derived", {}).pop("config_hash", None)
    return hashlib.sha256(json.dumps(clean, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _train_hash(cfg: dict) -> str:
    keep = {
        "seed": cfg["seed"],
        "data": {k: cfg["data"][k] for k in
                 ("system", "parameter", "regimes", "train_regimes",
                  "val_snapshots", "test_snapshots")},
        "solver": cfg["solver"], "sensors": cfg["sensors"],
        "model": cfg["model"], "train": cfg["train"],
    }
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:12]


def save(cfg: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))