"""Compare base SD and the trained LoRA using the same prompts and seeds."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from backend import MODE_BASE, MODE_LORA, LocalImageEngine

PROMPTS = (
    "A clean blue slide backdrop with circles and empty space on the right, no text",
    "A simple green poster with triangles and open space on the left, no lettering",
    "An orange geometric presentation background with lines and a balanced layout, no words",
)


def main() -> None:
    output = ROOT / "evidence/lora_comparison"
    output.mkdir(parents=True, exist_ok=True)
    engine = LocalImageEngine(ROOT)
    font_path = Path("C:/Windows/Fonts/msjh.ttc")
    font = ImageFont.truetype(str(font_path), 16) if font_path.exists() else ImageFont.load_default()
    sheet = Image.new("RGB", (2 * 320, 3 * 355), "white")
    draw = ImageDraw.Draw(sheet)
    results = []
    for index, prompt in enumerate(PROMPTS):
        base, base_file, _, base_meta, base_info = engine.generate(MODE_BASE, prompt, prompt, 42, 25, 7.5, "方形 512 × 512")
        tuned, tuned_file, _, tuned_meta, tuned_info = engine.generate(MODE_LORA, prompt, prompt, 42, 25, 7.5, "方形 512 × 512")
        base_name, tuned_name = f"{index + 1}_base.png", f"{index + 1}_lora.png"
        base.save(output / base_name)
        tuned.save(output / tuned_name)
        for col, (label, image) in enumerate((("基礎模型", base), ("自訓 LoRA", tuned))):
            sheet.paste(image.resize((300, 300), Image.Resampling.LANCZOS), (col * 320 + 10, index * 355 + 3))
            draw.text((col * 320 + 10, index * 355 + 308), f"{label} / 情境 {index + 1} / seed 42", font=font, fill="black")
        difference = float(np.abs(np.asarray(base, dtype=np.float32) - np.asarray(tuned, dtype=np.float32)).mean())
        results.append({
            "prompt": prompt, "seed": 42, "sampling_steps": 25, "guidance_scale": 7.5,
            "base_image": base_name, "lora_image": tuned_name,
            "base_output": base_file.relative_to(ROOT).as_posix(), "lora_output": tuned_file.relative_to(ROOT).as_posix(),
            "base_metadata": base_meta.relative_to(ROOT).as_posix(), "lora_metadata": tuned_meta.relative_to(ROOT).as_posix(),
            "mean_absolute_pixel_difference": round(difference, 3),
            "base_elapsed_seconds": base_info["elapsed_seconds"], "lora_elapsed_seconds": tuned_info["elapsed_seconds"],
        })
        print(f"完成 LoRA 對照 {index + 1}/3，平均像素差 {difference:.3f}", flush=True)
    sheet.save(output / "contact_sheet.png")
    (output / "results.json").write_text(json.dumps({"results": results,
        "interpretation": "像素差只表示輸出不同，是否改善風格及主題仍需人工判斷。"}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"對照圖：{output / 'contact_sheet.png'}", flush=True)


if __name__ == "__main__":
    main()
