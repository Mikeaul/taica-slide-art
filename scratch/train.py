"""Train the project's text-conditioned diffusion model from random weights."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset

from scratch.data import CaptionedImages
from scratch.diffusion import Diffusion
from scratch.model import TextConditionedUNet
from scratch.tokenizer import MAX_LENGTH, make_vocabulary


def _record(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def check_output_directory(output: Path, resume: Path | None, initial_step: int) -> None:
    if not output.exists() or not any(output.iterdir()):
        return
    if not resume:
        raise FileExistsError("自訓模型輸出目錄已有資料，請指定新的空目錄或使用 --resume 續訓。")
    if resume.resolve().parent != output.resolve():
        raise FileExistsError("從其他目錄續訓時，輸出目錄必須為空，以免覆寫既有結果。")
    existing = []
    for path in output.glob("checkpoint-*.pt"):
        try:
            existing.append(int(path.stem.split("-")[-1]))
        except ValueError:
            continue
    if existing and max(existing) > initial_step:
        raise ValueError("輸出目錄已有比所選 checkpoint 更新的結果，請先選擇最新 checkpoint。")


def load_expanded_vocabulary(model: TextConditionedUNet, checkpoint: dict, vocabulary: dict[str, int]) -> None:
    """Keep every old embedding and network weight while adding new token rows."""
    old_vocabulary = checkpoint["vocabulary"]
    if len(vocabulary) <= len(old_vocabulary) or any(vocabulary.get(token) != index for token, index in old_vocabulary.items()):
        raise ValueError("擴充詞彙表時必須保留舊詞彙及其編號，並加入新詞。")
    expected_config = dict(checkpoint["model_config"])
    expected_config["vocab_size"] = len(vocabulary)
    if expected_config != model.config:
        raise ValueError("擴充詞彙表時，除詞彙數量外的模型結構必須一致。")
    state = dict(checkpoint["model_state"])
    expanded = model.token_embedding.weight.detach().clone()
    old_embeddings = state["token_embedding.weight"]
    if old_embeddings.shape[0] != len(old_vocabulary) or old_embeddings.shape[1:] != expanded.shape[1:]:
        raise ValueError("Checkpoint 的詞彙向量維度不正確。")
    expanded[:len(old_vocabulary)] = old_embeddings
    state["token_embedding.weight"] = expanded
    model.load_state_dict(state)


@torch.inference_mode()
def validation_loss(model: TextConditionedUNet, diffusion: Diffusion, loader: DataLoader, device: torch.device, batches: int) -> tuple[float, float]:
    model.eval()
    generator = torch.Generator(device=device).manual_seed(8021)
    losses = []
    coarse_losses = []
    for index, (images, tokens) in enumerate(loader):
        if index >= batches:
            break
        images, tokens = images.to(device), tokens.to(device)
        noise = torch.randn(images.shape, generator=generator, device=device)
        times = torch.randint(0, diffusion.train_timesteps, (images.shape[0],), generator=generator, device=device)
        noisy = diffusion.add_noise(images, noise, times)
        prediction = model(noisy, times, tokens)
        target = diffusion.target(images, noise, times)
        losses.append(F.mse_loss(prediction.float(), target.float()).item())
        reconstructed = diffusion.predict_clean(noisy, prediction.float(), times)
        coarse_losses.append(F.mse_loss(F.avg_pool2d(reconstructed, 16), F.avg_pool2d(images, 16)).item())
    model.train()
    if not losses:
        raise ValueError("驗證集沒有可用資料。")
    return sum(losses) / len(losses), sum(coarse_losses) / len(coarse_losses)


def save_checkpoint(path: Path, model: TextConditionedUNet, optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler,
                    vocabulary: dict[str, int], step: int, config: dict, diffusion: Diffusion) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "model_config": model.config,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "vocabulary": vocabulary,
        "step": step,
        "train_timesteps": diffusion.train_timesteps,
        "prediction_type": diffusion.prediction_type,
        "train_config": config,
        "torch_version": str(torch.__version__),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state"] = torch.cuda.get_rng_state()
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="從隨機權重訓練文字條件擴散模型")
    parser.add_argument("--data", type=Path, default=Path("data/scratch"))
    parser.add_argument("--additional-data", type=Path, action="append", default=[],
                        help="額外資料集；與原資料集合併並打亂")
    parser.add_argument("--output", type=Path, default=Path("models/scratch"))
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--validate-every", type=int, default=100)
    parser.add_argument("--validation-batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--prediction-type", choices=("epsilon", "v_prediction"), default="v_prediction")
    parser.add_argument("--conditioning-dropout", type=float, default=0.1)
    parser.add_argument("--coarse-weight", type=float, default=0.0,
                        help="額外強調有條件樣本的低頻色彩與大致構圖")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--expand-vocabulary", action="store_true",
                        help="由舊詞彙 checkpoint 擴充新詞並重設最佳化器")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if min(args.max_steps, args.batch_size, args.gradient_accumulation, args.save_every, args.validate_every, args.validation_batches) <= 0:
        parser.error("步數、批次和檢查間隔必須為正整數。")
    if not 0 <= args.conditioning_dropout < 1:
        parser.error("條件 dropout 必須介於 0（含）與 1（不含）之間。")
    if args.coarse_weight < 0:
        parser.error("低頻損失權重不能為負數。")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("選擇了 CUDA，但 PyTorch 無法使用 GPU。")
    if args.expand_vocabulary and not args.resume:
        parser.error("--expand-vocabulary 需要 --resume 舊 checkpoint。")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))

    vocabulary = make_vocabulary()
    data_roots = [args.data, *args.additional_data]
    train_sets = [CaptionedImages(root / "train", vocabulary) for root in data_roots]
    validation_sets = [CaptionedImages(root / "validation", vocabulary) for root in data_roots]
    dataset = ConcatDataset(train_sets) if len(train_sets) > 1 else train_sets[0]
    validation = ConcatDataset(validation_sets) if len(validation_sets) > 1 else validation_sets[0]
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)
    # Select the same shuffled validation subset each time: the metadata is
    # grouped by label, so taking the first few batches would test only blue.
    validation_indices = list(range(len(validation)))
    random.Random(args.seed + 1).shuffle(validation_indices)
    val_loader = DataLoader(Subset(validation, validation_indices), batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = TextConditionedUNet(vocab_size=len(vocabulary), max_length=MAX_LENGTH).to(device)
    diffusion = Diffusion(device, prediction_type=args.prediction_type)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    amp_enabled = args.mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    initial_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        if checkpoint.get("prediction_type", "epsilon") != args.prediction_type:
            raise ValueError("Checkpoint 的預測目標與目前設定不同，不能直接續訓。")
        if args.expand_vocabulary:
            load_expanded_vocabulary(model, checkpoint, vocabulary)
            # An optimizer's embedding state has the old shape; intentionally
            # start a fresh optimizer/scaler for the expanded network.
        else:
            if checkpoint["vocabulary"] != vocabulary or checkpoint["model_config"] != model.config:
                raise ValueError("Checkpoint 的詞彙表或模型結構不符合目前程式。")
            model.load_state_dict(checkpoint["model_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            scaler.load_state_dict(checkpoint["scaler_state"])
        initial_step = int(checkpoint["step"])
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if device.type == "cuda" and "cuda_rng_state" in checkpoint:
            torch.cuda.set_rng_state(checkpoint["cuda_rng_state"].cpu())
    if initial_step >= args.max_steps:
        raise ValueError("--max-steps 必須大於 checkpoint 中的步數。")

    check_output_directory(args.output, args.resume, initial_step)

    args.output.mkdir(parents=True, exist_ok=True)
    config = {
        "data": str(args.data), "batch_size": args.batch_size, "gradient_accumulation": args.gradient_accumulation,
        "additional_data": [str(root) for root in args.additional_data],
        "resume": str(args.resume) if args.resume else None, "resume_step": initial_step,
        "expanded_vocabulary": args.expand_vocabulary, "optimizer_reset": bool(args.expand_vocabulary),
        "learning_rate": args.learning_rate, "seed": args.seed, "mixed_precision": amp_enabled, "device": str(device),
        "prediction_type": args.prediction_type, "conditioning_dropout": args.conditioning_dropout,
        "coarse_weight": args.coarse_weight,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    (args.output / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log_path = args.output / "training_log.jsonl"
    print(json.dumps({"event": "start", "step": initial_step, **config}, ensure_ascii=False), flush=True)
    iterator = iter(loader)
    model.train()
    start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    for step in range(initial_step + 1, args.max_steps + 1):
        total_loss = 0.0
        for _ in range(args.gradient_accumulation):
            try:
                images, tokens = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                images, tokens = next(iterator)
            images, tokens = images.to(device), tokens.to(device)
            dropped = torch.rand((tokens.shape[0],), device=device) < args.conditioning_dropout
            if dropped.any():
                tokens = tokens.clone()
                tokens[dropped] = 0
                tokens[dropped, 0] = vocabulary["<null>"] if "<null>" in vocabulary else vocabulary[" "]
            noise = torch.randn_like(images)
            times = torch.randint(0, diffusion.train_timesteps, (images.shape[0],), device=device)
            noisy = diffusion.add_noise(images, noise, times)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                predicted = model(noisy, times, tokens)
                loss = F.mse_loss(predicted.float(), diffusion.target(images, noise, times).float())
                if args.coarse_weight and (~dropped).any():
                    reconstructed = diffusion.predict_clean(noisy.float(), predicted.float(), times)
                    coarse_pred = F.avg_pool2d(reconstructed[~dropped], 16)
                    coarse_truth = F.avg_pool2d(images[~dropped], 16)
                    loss = loss + args.coarse_weight * F.mse_loss(coarse_pred, coarse_truth)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Step {step}: loss 不是有限數值；已停止訓練。")
            scaler.scale(loss / args.gradient_accumulation).backward()
            total_loss += loss.item() / args.gradient_accumulation
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if step == 1 or step % 10 == 0 or step == args.max_steps:
            record = {"event": "train", "step": step, "loss": total_loss, "elapsed_seconds": round(time.perf_counter() - start, 2)}
            if device.type == "cuda":
                record["peak_gpu_mib"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
            _record(log_path, record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
        if step % args.validate_every == 0 or step == args.max_steps:
            score, coarse_score = validation_loss(model, diffusion, val_loader, device, args.validation_batches)
            record = {"event": "validation", "step": step, "prediction_mse": score, "coarse_mse": coarse_score,
                      "elapsed_seconds": round(time.perf_counter() - start, 2)}
            _record(log_path, record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
        if step % args.save_every == 0 or step == args.max_steps:
            path = args.output / f"checkpoint-{step:06d}.pt"
            save_checkpoint(path, model, optimizer, scaler, vocabulary, step, config, diffusion)
            print(json.dumps({"event": "checkpoint", "step": step, "path": str(path)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
