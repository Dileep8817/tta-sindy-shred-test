
# The frozen metrics schema: one JSON per job.

import json
import platform
import time
from pathlib import Path
from typing import Any, Dict, List

SCHEMA_VERSION = "1.0"

def new_record(cfg: dict, run_id: str, stage: str) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION, "run_id": run_id, "stage": stage,
        "config_hash": cfg["derived"]["config_hash"],
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": platform.node(), "config": cfg,
        "family": {}, "inference": [], "arms": [],
        "status": "running", "wall_time_s": None,
    }

def family_record(xi0, xi1, per_regime: List[dict]) -> dict:
    n0, n1 = float(xi0.norm()), float(xi1.norm())
    return {"xi0_norm": n0, "xi1_norm": n1,
            "ratio": n1 / n0 if n0 > 0 else float("nan"),
            "per_regime": per_regime}

def inference_record(mu: float, c_true: float, result) -> dict:
    d = result.diag
    return {"mu": float(mu), "c_true": float(c_true),
            "c_dyn": result.c_dyn, "c_dec": result.c_dec,
            "c_dyn_err": result.c_dyn - float(c_true),
            "lm_iters": d.n_iter, "lm_accept": d.n_accept,
            "lm_reject": d.n_reject, "lm_stop": d.stop_reason,
            "J_init": d.loss_init, "J_final": d.loss_final,
            "grid_c": d.grid_c, "grid_loss": d.grid_loss}

def arm_record(mu: float, arm: str, horizon: int, latent_rel: float,
               decoded_rel: float, by_channel: dict, rho_max: float) -> dict:
    return {"mu": float(mu), "arm": arm, "horizon": int(horizon),
            "latent_rel": float(latent_rel), "decoded_rel": float(decoded_rel),
            "decoded_rel_by_channel": {str(k): float(v) for k, v in by_channel.items()},
            "rho_max": float(rho_max)}

def write(record: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, default=str))