"""Measure only the dominant-color match of an existing scratch evaluation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from scratch.schema import COLORS


def mean_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32).mean(axis=(0, 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="依原始資料的平均顏色量測生成結果")
    parser.add_argument("--data", type=Path, default=Path("data/scratch/train"))
    parser.add_argument("--evaluation", type=Path, default=Path("evidence/scratch_eval_selected"))
    args = parser.parse_args()
    by_color: dict[str, list[np.ndarray]] = defaultdict(list)
    seen_conditions = set()
    for line in (args.data / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        condition = (item["color"], item["shape"], item["layout"])
        if condition not in seen_conditions:
            seen_conditions.add(condition)
            by_color[item["color"]].append(mean_rgb(args.data / item["file_name"]))
    prototypes = {color: np.stack(by_color[color]).mean(axis=0) for color in COLORS}
    evaluation = json.loads((args.evaluation / "results.json").read_text(encoding="utf-8"))
    rows = []
    for item in evaluation["results"]:
        wanted = item["prompt"].split()[0]
        rgb = mean_rgb(args.evaluation / item["image"])
        distances = {color: float(np.linalg.norm(rgb - prototype)) for color, prototype in prototypes.items()}
        predicted = min(distances, key=distances.get)
        rows.append({"prompt": item["prompt"], "seed": item["seed"], "image": item["image"],
                     "mean_rgb": [round(float(value), 2) for value in rgb], "detected_color": predicted,
                     "matches": predicted == wanted})
    result = {
        "method": "以每張生成圖的平均 RGB，選擇最接近的訓練資料色彩原型；只量測主色，不評估圖形或留白。",
        "prototypes": {color: [round(float(value), 2) for value in rgb] for color, rgb in prototypes.items()},
        "matches": sum(row["matches"] for row in rows), "total": len(rows), "results": rows,
    }
    path = args.evaluation / "color_measurement.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"主色符合：{result['matches']}/{result['total']}；結果：{path}")


if __name__ == "__main__":
    main()
