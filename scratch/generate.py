"""Generate and save native-resolution images from a trained local checkpoint."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from PIL import Image

from scratch.diffusion import Diffusion
from scratch.model import TextConditionedUNet
from scratch.tokenizer import encode, normalize_prompt


def load_model(path: Path, device: torch.device) -> tuple[TextConditionedUNet, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = TextConditionedUNet(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint


def generate(model: TextConditionedUNet, checkpoint: dict, prompt: str, seed: int, steps: int,
             device: torch.device, guidance_scale: float = 1.0) -> Image.Image:
    canonical = normalize_prompt(prompt)
    tokens = torch.tensor([encode(canonical, checkpoint["vocabulary"])], dtype=torch.long, device=device)
    dropout = checkpoint.get("train_config", {}).get("conditioning_dropout", 0.0)
    unconditional = None
    if dropout > 0:
        unconditional = torch.zeros_like(tokens)
        vocabulary = checkpoint["vocabulary"]
        unconditional[:, 0] = vocabulary["<null>"] if "<null>" in vocabulary else vocabulary[" "]
    output = Diffusion(device, checkpoint["train_timesteps"], checkpoint.get("prediction_type", "epsilon")).sample(
        model, tokens, seed=seed, steps=steps, unconditional_ids=unconditional, guidance_scale=guidance_scale
    )
    pixels = (output[0].permute(1, 2, 0).cpu().numpy() * 127.5 + 127.5).clip(0, 255).astype(np.uint8)
    return Image.fromarray(pixels)


def save_output(image: Image.Image, output_dir: Path, metadata: dict) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%Y%m%d_%H%M%S}_{metadata['seed']}_{uuid4().hex[:8]}"
    native_path = output_dir / f"{stem}_64.png"
    enlarged_path = output_dir / f"{stem}_512.png"
    metadata_path = output_dir / f"{stem}.json"
    image.save(native_path, format="PNG")
    image.resize((512, 512), Image.Resampling.BICUBIC).save(enlarged_path, format="PNG")
    metadata.update({"native_image": native_path.name, "enlarged_image": enlarged_path.name, "native_size": [64, 64], "output_size": [512, 512]})
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return native_path, enlarged_path, metadata_path


def main() -> None:
    parser = argparse.ArgumentParser(description="以自行訓練的小模型產生幾何背景")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=Path("outputs/scratch"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(args.checkpoint, device)
    image = generate(model, checkpoint, args.prompt, args.seed, args.steps, device, args.guidance_scale)
    paths = save_output(image, args.output, {
        "mode": "scratch", "input_prompt": args.prompt, "canonical_prompt": normalize_prompt(args.prompt),
        "seed": args.seed, "sampling_steps": args.steps, "guidance_scale": args.guidance_scale, "checkpoint": str(args.checkpoint),
        "training_step": checkpoint["step"], "device": str(device), "torch_version": str(torch.__version__),
    })
    print(json.dumps({"native": str(paths[0]), "enlarged": str(paths[1]), "metadata": str(paths[2])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
