"""Create an original, reproducible dataset of simple presentation icons."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

from scratch.schema import COLORS, OBJECTS, canonical_prompt
from scripts.create_dataset import _mix, build_dataset


def make_object_image(color: str, subject: str, layout: str, seed: int, size: int = 64) -> Image.Image:
    canonical_prompt(color, subject, layout)
    if subject not in OBJECTS or size < 32:
        raise ValueError("Only the supported objects and images of at least 32 pixels are allowed.")
    rng = random.Random(seed)
    scale = 3
    side = size * scale
    base = tuple(max(0, min(255, value + rng.randint(-12, 12))) for value in COLORS[color])
    top = _mix(base, (255, 255, 255), rng.uniform(0.06, 0.22))
    bottom = _mix(base, (0, 0, 0), rng.uniform(0.01, 0.10))
    image = Image.new("RGB", (side, side))
    draw = ImageDraw.Draw(image)
    for y in range(side):
        draw.line((0, y, side, y), fill=_mix(top, bottom, y / max(1, side - 1)))

    center_x = {"左側留白": 46.5, "右側留白": 17.5, "均衡分布": 32}[layout] + rng.uniform(-1.0, 1.0)
    center_y = 32 + rng.uniform(-2.0, 2.0)
    factor = rng.uniform(0.91, 1.03)
    unit = side / 64

    def p(x: float, y: float) -> tuple[int, int]:
        return (round((center_x + x * factor) * unit), round((center_y + y * factor) * unit))

    def box(x1: float, y1: float, x2: float, y2: float) -> tuple[int, int, int, int]:
        return (*p(x1, y1), *p(x2, y2))

    def polygon(points: list[tuple[float, float]], fill, outline) -> None:
        draw.polygon([p(*point) for point in points], fill=fill, outline=outline, width=max(1, round(unit)))

    line = max(1, round(0.9 * unit))
    dark = _mix(base, (0, 0, 0), 0.64)
    white = _mix(base, (255, 255, 255), rng.uniform(0.90, 0.97))
    pale = _mix(base, (255, 255, 255), 0.69)
    if subject == "杯子":
        # Draw the hollow handle before the mug body, so its left side is hidden.
        draw.ellipse(box(4, -7, 15, 5), fill=white, outline=dark, width=line)
        draw.ellipse(box(7, -4, 12, 2), fill=image.getpixel(p(10, -1)), outline=dark, width=line)
        polygon([(-11, -9), (9, -9), (8, 9), (5, 13), (-8, 13), (-11, 9)], white, dark)
        draw.ellipse(box(-11, -12, 9, -6), fill=pale, outline=dark, width=line)
        draw.arc(box(-6, -21, -1, -13), 175, 350, fill=white, width=line)
        draw.arc(box(1, -21, 6, -13), 175, 350, fill=white, width=line)
    elif subject == "書本":
        polygon([(-11, -15), (8, -12), (8, 13), (-11, 16)], white, dark)
        polygon([(-11, -15), (5, -17), (11, -14), (11, 11), (5, 13), (-11, 16)], pale, dark)
        draw.line([p(-7, -13), p(-7, 12)], fill=dark, width=line)
        draw.line([p(-3, -5), p(6, -6)], fill=white, width=line)
        draw.line([p(-3, -1), p(6, -2)], fill=white, width=line)
        draw.line([p(5, 13), p(10, 11)], fill=white, width=line)
    else:
        leaf = _mix((22, 111, 67), (255, 255, 255), rng.uniform(0.06, 0.22))
        draw.line([p(0, 5), p(0, -14)], fill=white, width=max(line, round(1.2 * unit)))
        polygon([(-1, -5), (-10, -8), (-13, -15), (-7, -15), (-2, -12)], leaf, white)
        polygon([(1, -9), (7, -16), (13, -15), (10, -8), (1, -4)], leaf, white)
        polygon([(-1, -13), (-6, -19), (-3, -23), (0, -19), (2, -13)], leaf, white)
        polygon([(-11, 4), (11, 4), (8, 16), (-8, 16)], pale, dark)
        draw.rounded_rectangle(box(-12, 2, 12, 6), radius=round(1.5 * unit), fill=white, outline=dark, width=line)
    return image.resize((size, size), Image.Resampling.LANCZOS)


def main() -> None:
    parser = argparse.ArgumentParser(description="建立杯子、書本與盆栽的原創圖示資料集")
    parser.add_argument("--output", type=Path, default=Path("data/objects"))
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=32000000)
    parser.add_argument("--train-per-condition", type=int, default=210)
    parser.add_argument("--validation-per-condition", type=int, default=45)
    parser.add_argument("--test-per-condition", type=int, default=45)
    args = parser.parse_args()
    summary = build_dataset(
        args.output,
        {"train": args.train_per_condition, "validation": args.validation_per_condition, "test": args.test_per_condition},
        args.seed, args.size, subjects=OBJECTS, image_fn=make_object_image,
        description="Project-generated simple cup, book, and potted plant icons",
        source="original procedural drawings by scripts/create_object_dataset.py",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
