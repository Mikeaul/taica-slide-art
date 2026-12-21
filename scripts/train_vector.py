"""Train the original conditional vector generator from random weights."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from vector_art.catalog import ROLES, SUBJECTS, TYPES
from vector_art.model import VectorGenerator


def load_split(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    with np.load(path, allow_pickle=False) as arrays:
        keys = ("subject", "variation", "kind", "fill", "stroke", "coords", "coord_mask", "width")
        return {key: torch.from_numpy(arrays[key].copy()).to(device) for key in keys}


def loss_and_metrics(prediction: dict[str, torch.Tensor], target: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
    active = target["kind"].ne(0)
    weights = torch.tensor([.30, *([1.0] * (len(TYPES) - 1))], device=target["kind"].device)
    kind_loss = F.cross_entropy(prediction["kind"].reshape(-1, len(TYPES)), target["kind"].reshape(-1).long(), weight=weights)
    fill_loss = F.cross_entropy(prediction["fill"][active], target["fill"][active].long())
    stroke_loss = F.cross_entropy(prediction["stroke"][active], target["stroke"][active].long())
    coord_mask = target["coord_mask"].float()
    coord_diff = prediction["coords"] - target["coords"]
    coord_loss = (coord_diff.square() * coord_mask).sum() / coord_mask.sum().clamp_min(1)
    width_diff = (prediction["width"] - target["width"]) / .05
    width_loss = (width_diff.square() * active).sum() / active.sum().clamp_min(1)
    loss = kind_loss + .5 * fill_loss + .5 * stroke_loss + 5 * coord_loss + .5 * width_loss
    with torch.no_grad():
        metrics = {
            "loss": float(loss.item()),
            "kind_accuracy_active": float((prediction["kind"].argmax(-1)[active] == target["kind"][active]).float().mean().item()),
            "kind_accuracy_all": float((prediction["kind"].argmax(-1) == target["kind"]).float().mean().item()),
            "fill_accuracy_active": float((prediction["fill"].argmax(-1)[active] == target["fill"][active]).float().mean().item()),
            "stroke_accuracy_active": float((prediction["stroke"].argmax(-1)[active] == target["stroke"][active]).float().mean().item()),
            "coordinate_mae": float((coord_diff.abs() * coord_mask).sum().item() / coord_mask.sum().item()),
            "width_mae": float(((prediction["width"] - target["width"]).abs() * active).sum().item() / active.sum().item()),
        }
    return loss, metrics


@torch.inference_mode()
def evaluate(model: VectorGenerator, data: dict[str, torch.Tensor]) -> dict:
    model.eval()
    _, metrics = loss_and_metrics(model(data["subject"].long(), data["variation"].float()), data)
    model.train()
    return {key: round(value, 7) for key, value in metrics.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="從隨機權重訓練自製向量物件模型")
    parser.add_argument("--data", type=Path, default=Path("data/vector"))
    parser.add_argument("--output", type=Path, default=Path("models/vector"))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--validate-every", type=int, default=250)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.validate_every, args.save_every) <= 0 or args.learning_rate <= 0:
        parser.error("訓練步數、批次、間隔和學習率必須大於零。")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("模型輸出目錄不是空的，請指定新目錄以保留既有權重。")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("指定 CUDA，但 PyTorch 找不到可用 GPU。")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    train = load_split(args.data / "train.npz", device)
    validation = load_split(args.data / "validation.npz", device)
    test = load_split(args.data / "test.npz", device)
    dataset_manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    model = VectorGenerator().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {"data": str(args.data), "steps": args.steps, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
              "seed": args.seed, "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "parameters": sum(parameter.numel() for parameter in model.parameters()), "initialized_from_pretrained_weights": False,
              "dataset_splits": dataset_manifest["splits"]}
    (args.output / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log = args.output / "training_log.jsonl"
    start = time.perf_counter()
    model.train()

    def record(item: dict) -> None:
        with log.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(json.dumps(item, ensure_ascii=False), flush=True)

    def save(path: Path, step: int, metrics: dict | None) -> None:
        payload = {"format_version": 1, "step": step, "model_config": model.config,
                   "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                   "subjects": list(SUBJECTS), "types": list(TYPES), "roles": list(ROLES),
                   "train_config": config, "metrics": metrics}
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    print(json.dumps({"event": "start", **config}, ensure_ascii=False), flush=True)
    for step in range(1, args.steps + 1):
        indices = torch.randint(len(train["subject"]), (args.batch_size,), device=device)
        batch = {key: value[indices] for key, value in train.items()}
        prediction = model(batch["subject"].long(), batch["variation"].float())
        loss, _ = loss_and_metrics(prediction, batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Step {step}: loss is not finite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        optimizer.step()
        if step % 100 == 0 or step == 1:
            record({"event": "train", "step": step, "loss": round(float(loss.item()), 7),
                    "elapsed_seconds": round(time.perf_counter() - start, 2)})
        if step % args.validate_every == 0 or step == args.steps:
            record({"event": "validation", "step": step, **evaluate(model, validation),
                    "elapsed_seconds": round(time.perf_counter() - start, 2)})
        if step % args.save_every == 0 and step < args.steps:
            save(args.output / f"checkpoint-{step:06d}.pt", step, None)
    scores = {"validation": evaluate(model, validation), "test": evaluate(model, test),
              "interpretation": "These splits contain unseen variations of the same hand-authored subject programs, not unseen object classes."}
    save(args.output / "final.pt", args.steps, scores)
    (args.output / "metrics.json").write_text(json.dumps(scores, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    record({"event": "complete", "step": args.steps, "elapsed_seconds": round(time.perf_counter() - start, 2), **scores})


if __name__ == "__main__":
    main()
