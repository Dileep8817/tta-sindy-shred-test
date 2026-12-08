
# Helpers shared by the stage scripts: paths, seeding, timing, failure capture

import argparse
import contextlib
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psindy_shred_tta import config as cfgmod
from psindy_shred_tta import metrics


def parse_args(description: str) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints"))
    return p.parse_args()


def load_config(args) -> dict:
    cfg = cfgmod.load_resolved(args.config)
    if args.data_dir is not None:
        cfg["data"]["dir"] = args.data_dir
    return cfg


def set_seeds(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        return torch.device("cpu")
    return torch.device(name)


def load_checkpoint(path, device: torch.device):
    model = torch.load(path, weights_only=False, map_location=device)
    model._shred.to(device)
    model._shred.device = device
    model._device = device
    model._shred.eval()
    for p in model._shred.parameters():
        p.requires_grad_(False)
    return model


def dataset_path(cfg: dict) -> Path:
    import hashlib, json
    key = {"solver": cfg["solver"], "regimes": cfg["data"]["regimes"]}
    h = hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return Path(cfg["data"]["dir"]) / f"{cfg['data']['system']}_{h}.npz"


def checkpoint_path(cfg: dict, root) -> Path:
    return Path(root) / f"train_{cfg['derived']['train_hash']}_s{cfg['seed']:02d}.pt"


def peak_memory_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 1024 ** 3


@contextlib.contextmanager
def job(cfg: dict, run_id: str, stage: str, out_path):
    record = metrics.new_record(cfg, run_id, stage)
    start = time.time()
    try:
        yield record
        record["status"] = "ok"
    except Exception as exc:
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
        print(record["traceback"], file=sys.stderr)
    finally:
        record["wall_time_s"] = time.time() - start
        record["peak_mem_gb"] = peak_memory_gb()
        metrics.write(record, out_path)
        print(f"[{stage}] {run_id} {record['status']} "
              f"{record['wall_time_s']:.1f}s -> {out_path}")
    if record["status"] == "failed":
        sys.exit(1)