"""Save a reproducible visual comparison of the scratch model's conditions."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from scratch.generate import generate, load_model


PROMPTS = ("藍色 圓形 右側留白", "綠色 三角形 左側留白", "橘色 線條 均衡分布")
SEEDS = (11, 21, 31, 41, 51)


def main() -> None:
    parser = argparse.ArgumentParser(description="實測自訓模型對不同文字條件的輸出")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("evidence/scratch_eval"))
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--prompt", action="append", default=None,
                        help="可重複指定欲比較的條件；未指定時使用原本三組幾何條件")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("結果目錄不是空的，請指定新的目錄以保留舊結果。")
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(args.checkpoint, device)
    font_path = Path("C:/Windows/Fonts/msjh.ttc")
    font = ImageFont.truetype(str(font_path), 14) if font_path.exists() else ImageFont.load_default()
    prompts = args.prompt or PROMPTS
    sheet = Image.new("RGB", (len(args.seeds) * 160, len(prompts) * 176), "white")
    draw = ImageDraw.Draw(sheet)
    results = []
    started = time.perf_counter()
    for row, prompt in enumerate(prompts):
        for col, seed in enumerate(args.seeds):
            start = time.perf_counter()
            image = generate(model, checkpoint, prompt, seed, args.steps, device, args.guidance_scale)
            filename = f"condition{row + 1}_seed{seed}.png"
            image.save(args.output / filename)
            sheet.paste(image.resize((144, 144), Image.Resampling.NEAREST), (col * 160 + 8, row * 176 + 2))
            draw.text((col * 160 + 5, row * 176 + 148), f"{prompt} / {seed}", fill="black", font=font)
            results.append({"prompt": prompt, "seed": seed, "image": filename, "elapsed_seconds": round(time.perf_counter() - start, 3)})
            print(f"完成 {prompt} seed={seed}", flush=True)
    sheet.save(args.output / "contact_sheet.png")
    summary = {"checkpoint": str(args.checkpoint), "training_step": checkpoint["step"], "device": str(device),
               "sampling_steps": args.steps, "guidance_scale": args.guidance_scale,
               "elapsed_seconds": round(time.perf_counter() - started, 2),
               "human_quality_assessment": "待人工檢查主色、物件或形狀與留白；不能只依 loss 判定。", "results": results}
    (args.output / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"contact_sheet": str(args.output / "contact_sheet.png"), "count": len(results)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
