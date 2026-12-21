"""Generate reproducible general-object examples with the local SD base model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

from PIL import Image, ImageDraw

from backend import MODE_BASE, LocalImageEngine


EXAMPLES = (
    ("cup", "A white ceramic coffee mug on a wooden table, soft daylight, realistic product photography, no text", 42),
    ("book", "A red hardcover book on a wooden table, soft daylight, realistic product photography, no text", 43),
    ("plant", "A small potted green plant on a clean desk, soft daylight, realistic product photography, no text", 44),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="以 Stable Diffusion 基礎模型實測一般物件")
    parser.add_argument("--output", type=Path, default=Path("evidence/general_objects"))
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("結果目錄不是空的，請指定新的目錄以保留舊結果。")
    args.output.mkdir(parents=True, exist_ok=True)
    engine = LocalImageEngine()
    sheet = Image.new("RGB", (3 * 320, 350), "white")
    draw = ImageDraw.Draw(sheet)
    results = []
    for index, (label, prompt, seed) in enumerate(EXAMPLES):
        image, png, _, metadata, info = engine.generate(
            MODE_BASE, prompt, prompt, seed, args.steps, 7.5, "方形 512 × 512"
        )
        image.save(args.output / f"{label}.png")
        sheet.paste(image.resize((320, 320), Image.Resampling.LANCZOS), (index * 320, 0))
        draw.text((index * 320 + 8, 326), f"{label} / seed {seed} / SD base", fill="black")
        results.append({"subject": label, "prompt": prompt, "seed": seed, "source_image": png.relative_to(engine.root).as_posix(),
                        "source_metadata": metadata.relative_to(engine.root).as_posix(), "elapsed_seconds": info["elapsed_seconds"]})
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    sheet.save(args.output / "contact_sheet.png")
    (args.output / "results.json").write_text(
        json.dumps({"mode": MODE_BASE, "sampling_steps": args.steps, "guidance_scale": 7.5,
                    "results": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
