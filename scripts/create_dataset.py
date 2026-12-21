"""Create original, captioned geometric images for the scratch model.

Run from the project directory:
    python -m scripts.create_dataset

This writes only to a new, empty output directory. Each split receives unique
random seeds and a JSONL manifest that records the actual generated files.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, __version__ as pillow_version

from scratch.schema import COLORS, LAYOUTS, SHAPES, canonical_prompt


def _mix(a: tuple[int, int, int], b: tuple[int, int, int], amount: float) -> tuple[int, int, int]:
    return tuple(round(x * (1 - amount) + y * amount) for x, y in zip(a, b))


def make_image(color: str, shape: str, layout: str, seed: int, size: int = 64) -> Image.Image:
    """Draw one independent synthetic training image from a recorded seed."""
    if size < 32:
        raise ValueError("Image size must be at least 32 pixels.")
    canonical_prompt(color, shape, layout)
    if shape not in SHAPES:
        raise ValueError("This generator supports only the geometric subjects.")
    rng = random.Random(seed)
    scale = 2
    side = size * scale
    base = COLORS[color]
    base = tuple(max(0, min(255, c + rng.randint(-12, 12))) for c in base)
    top = _mix(base, (255, 255, 255), rng.uniform(0.06, 0.22))
    bottom = _mix(base, (0, 0, 0), rng.uniform(0.01, 0.10))
    image = Image.new("RGB", (side, side))
    draw = ImageDraw.Draw(image)
    for y in range(side):
        draw.line((0, y, side, y), fill=_mix(top, bottom, y / max(1, side - 1)))

    if layout == "左側留白":
        ranges = [(int(side * 0.56), int(side * 0.96))]
    elif layout == "右側留白":
        ranges = [(int(side * 0.04), int(side * 0.44))]
    else:
        ranges = [(int(side * 0.04), int(side * 0.44)), (int(side * 0.56), int(side * 0.96))]

    count = rng.randint(5, 9)
    for index in range(count):
        left, right = ranges[index % len(ranges)]
        radius = rng.randint(max(3, side // 24), max(4, side // 14))
        center_x = rng.randint(left + radius, right - radius)
        center_y = rng.randint(radius + 2, side - radius - 3)
        ink = _mix(base, (255, 255, 255), rng.uniform(0.62, 0.94))
        if shape == "圓形":
            box = (center_x - radius, center_y - radius, center_x + radius, center_y + radius)
            if rng.random() < 0.55:
                draw.ellipse(box, fill=ink)
            else:
                draw.ellipse(box, outline=ink, width=max(2, side // 64))
        elif shape == "三角形":
            points = [
                (center_x, center_y - radius),
                (center_x - radius, center_y + radius),
                (center_x + radius, center_y + radius),
            ]
            draw.polygon(points, fill=ink)
        else:
            # Clamp line endpoints to the occupied region so the promised
            # title space remains clear.
            x1 = max(left, center_x - radius)
            x2 = min(right, center_x + radius)
            tilt = rng.randint(-radius, radius)
            y1 = max(0, min(side - 1, center_y - tilt))
            y2 = max(0, min(side - 1, center_y + tilt))
            draw.line((x1, y1, x2, y2), fill=ink, width=max(2, side // 48))

    return image.resize((size, size), Image.Resampling.LANCZOS)


def build_dataset(output: Path, counts: dict[str, int], seed: int, size: int, *,
                  subjects: tuple[str, ...] = SHAPES, image_fn=make_image,
                  description: str = "Project-generated geometric presentation backgrounds",
                  source: str = "original procedural drawings by scripts/create_dataset.py") -> dict:
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"輸出資料夾不是空的，為避免覆寫而停止：{output}")
    if any(count <= 0 for count in counts.values()):
        raise ValueError("每個切分的每組條件數量都必須大於 0。")
    output.mkdir(parents=True, exist_ok=True)
    combinations = list(itertools.product(COLORS, subjects, LAYOUTS))
    summary = {
        "format_version": 1,
        "description": description,
        "source": source,
        "pillow_version": pillow_version,
        "image_size": size,
        "base_seed": seed,
        "condition_combinations": len(combinations),
        "samples_per_condition": counts,
        "splits": {},
    }
    seen_hashes: set[str] = set()
    sequence = 0
    for split, samples_per_condition in counts.items():
        split_dir = output / split
        image_dir = split_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=False)
        metadata_path = split_dir / "metadata.jsonl"
        total = 0
        with metadata_path.open("w", encoding="utf-8", newline="\n") as metadata:
            for color, shape, layout in combinations:
                for _ in range(samples_per_condition):
                    image_seed = seed + sequence
                    sequence += 1
                    filename = f"{total:06d}.png"
                    image_path = image_dir / filename
                    image_fn(color, shape, layout, image_seed, size).save(image_path, format="PNG", compress_level=3)
                    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                    if digest in seen_hashes:
                        raise RuntimeError(f"偵測到重複圖片，請更換亂數種子：{image_path}")
                    seen_hashes.add(digest)
                    item = {
                        "file_name": f"images/{filename}",
                        "text": canonical_prompt(color, shape, layout),
                        "color": color,
                        "shape": shape,
                        "layout": layout,
                        "seed": image_seed,
                        "sha256": digest,
                    }
                    metadata.write(json.dumps(item, ensure_ascii=False) + "\n")
                    total += 1
                print(f"{split}: {color} / {shape} / {layout} 已完成，共 {total} 張", flush=True)
        summary["splits"][split] = {"images": total, "metadata": f"{split}/metadata.jsonl"}
    (output / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="建立可追溯的原創幾何背景資料集")
    parser.add_argument("--output", type=Path, default=Path("data/scratch"))
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--train-per-condition", type=int, default=210)
    parser.add_argument("--validation-per-condition", type=int, default=45)
    parser.add_argument("--test-per-condition", type=int, default=45)
    args = parser.parse_args()
    summary = build_dataset(
        args.output,
        {"train": args.train_per_condition, "validation": args.validation_per_condition, "test": args.test_per_condition},
        args.seed,
        args.size,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
