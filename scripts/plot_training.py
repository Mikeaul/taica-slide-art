"""Plot recorded scratch validation MSE and LoRA training loss."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def load_validation(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [row for row in rows if row.get("event") == "validation" and "prediction_mse" in row]


def main() -> None:
    first = load_validation(ROOT / "models/scratch/word/training_log.jsonl")
    continuation = load_validation(ROOT / "models/scratch/coarse/training_log.jsonl")
    lora_events = []
    for path in (ROOT / "models/lora/final/logs").rglob("*tfevents*"):
        accumulator = EventAccumulator(str(path))
        accumulator.Reload()
        if "train_loss" in accumulator.Tags().get("scalars", []):
            lora_events.extend(accumulator.Scalars("train_loss"))
    lora_events.sort(key=lambda event: event.step)
    if not first or not continuation or not lora_events:
        raise RuntimeError("缺少可繪圖的訓練或驗證紀錄。")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    axes[0].plot([row["step"] for row in first], [row["prediction_mse"] for row in first],
                 marker="o", color="#2563eb", label="Initial training")
    axes[0].plot([row["step"] for row in continuation], [row["prediction_mse"] for row in continuation],
                 marker="o", color="#0f766e", label="Continuation with coarse loss")
    axes[0].axvline(6000, color="#64748b", linestyle="--", linewidth=1)
    axes[0].set(title="Scratch model: validation error", xlabel="Optimizer step", ylabel="Prediction MSE (lower is better)")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    steps = np.array([event.step for event in lora_events])
    losses = np.array([event.value for event in lora_events])
    axes[1].plot(steps, losses, color="#94a3b8", alpha=0.45, linewidth=0.8, label="Per-step training loss")
    if len(losses) >= 20:
        moving = np.convolve(losses, np.ones(20) / 20, mode="valid")
        axes[1].plot(steps[19:], moving, color="#c2410c", linewidth=2, label="20-step moving average")
    axes[1].set(title="LoRA: training loss", xlabel="Optimizer step", ylabel="Training loss")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.suptitle("Observed training records (different models and objectives)", fontsize=14)
    output = ROOT / "evidence/training_curves.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"已輸出實際訓練曲線：{output}")


if __name__ == "__main__":
    main()
