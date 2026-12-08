
# Shared figure style and simple field plots.

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

STYLE = {
    "figure.dpi": 130, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.alpha": 0.18,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
}

def set_style() -> None:
    plt.rcParams.update(STYLE)

def save(fig, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)

def field_grid(fields: dict, ny: int, nx: int, times, title: str = ""):
    rows, cols = len(fields), len(times)
    fig, axes = plt.subplots(rows, cols, figsize=(2.0 * cols, 2.0 * rows),
                             squeeze=False, constrained_layout=True)
    vmax = max(float(np.abs(np.asarray(v)).max()) for v in fields.values())
    for r, (label, arr) in enumerate(fields.items()):
        arr = np.asarray(arr)
        for c, t in enumerate(times):
            ax = axes[r][c]
            ax.imshow(arr[t].reshape(ny, nx), cmap="RdBu_r", vmin=-vmax,
                      vmax=vmax, origin="lower")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if r == 0:
                ax.set_title(f"t={t}")
            if c == 0:
                ax.set_ylabel(label)
    if title:
        fig.suptitle(title)
    return fig