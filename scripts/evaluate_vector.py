"""Render every supported object from the trained vector model for review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from vector_art.catalog import SUBJECTS
from vector_art.inference import generate, load_model
from vector_art.prompts import THEMES
from vector_art.render import render_png, render_svg


def main() -> None:
    parser = argparse.ArgumentParser(description="檢查自訓向量模型的各物件輸出")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/vector/final.pt"))
    parser.add_argument("--output", type=Path, default=Path("evidence/vector_model_samples"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 42])
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("結果目錄不是空的，請指定新目錄以保留舊結果。")
    args.output.mkdir(parents=True, exist_ok=True)
    model, checkpoint = load_model(args.checkpoint)
    cell_w, cell_h = 180, 194
    columns = 5
    rows = ((len(SUBJECTS) + columns - 1) // columns) * len(args.seeds)
    sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), "white")
    font_path = Path("C:/Windows/Fonts/msjh.ttc")
    font = ImageFont.truetype(str(font_path), 14) if font_path.exists() else ImageFont.load_default()
    draw = ImageDraw.Draw(sheet)
    themes = list(THEMES)
    records = []
    for seed_index, seed in enumerate(args.seeds):
        for subject_index, subject in enumerate(SUBJECTS):
            theme = themes[subject_index % len(themes)]
            shapes = generate(model, subject, seed)
            image = render_png(shapes, theme, 160, 160, "均衡分布", transparent=True)
            filename = f"subject{subject_index + 1:02d}_seed{seed}.png"
            image.save(args.output / filename)
            x = (subject_index % columns) * cell_w
            y = (seed_index * 4 + subject_index // columns) * cell_h
            tile = Image.new("RGBA", (160, 160), (246, 248, 252, 255))
            tile.alpha_composite(image)
            sheet.paste(tile.convert("RGB"), (x + 10, y + 2))
            draw.text((x + 10, y + 165), f"{theme} {subject} / {seed}", fill="black", font=font)
            records.append({"subject": subject, "theme": theme, "seed": seed, "image": filename,
                            "primitive_count": len(shapes)})
    # Save a real SVG from the same network, not the training drawing program.
    example = generate(model, "相機", 42)
    (args.output / "camera_seed42.svg").write_text(
        render_svg(example, "藍色", 1024, 1024, "均衡分布", True), encoding="utf-8"
    )
    sheet.save(args.output / "contact_sheet.png")
    (args.output / "results.json").write_text(json.dumps({"checkpoint": str(args.checkpoint),
        "training_step": checkpoint["step"], "description": "Model-generated primitives; human visual inspection required.",
        "samples": records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"samples": len(records), "contact_sheet": str(args.output / "contact_sheet.png")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
