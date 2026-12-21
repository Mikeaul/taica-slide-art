"""Plot observed validation errors during the mixed object/geometry continuation."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    log = ROOT / "models/scratch/objects/training_log.jsonl"
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    validation = [row for row in rows if row.get("event") == "validation"]
    if not validation:
        raise ValueError("物件模型尚無驗證紀錄。")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for axis, key, title, color in ((axes[0], "prediction_mse", "Prediction MSE", "#2563eb"),
                                     (axes[1], "coarse_mse", "Coarse MSE", "#0f766e")):
        axis.plot([item["step"] for item in validation], [item[key] for item in validation],
                  marker="o", color=color)
        axis.set(title=title, xlabel="Total optimizer step", ylabel="Validation error")
        axis.grid(alpha=0.25)
    fig.suptitle("Object continuation: fixed batches from mixed validation data")
    destination = ROOT / "evidence/object_training_curve.png"
    fig.savefig(destination, dpi=160)
    plt.close(fig)
    print(destination)


if __name__ == "__main__":
    main()
