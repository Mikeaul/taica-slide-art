"""Create original 512px geometric artwork and English captions for LoRA.

These are deliberately limited to presentation-background style; they are not
photographs and cannot teach the model arbitrary new objects. Train, validation,
and test use distinct seeds and separate directories.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

from scratch.schema import COLORS, LAYOUTS, SHAPES
from scripts.create_dataset import make_image

COLOR_WORDS = {"藍色": "blue", "綠色": "green", "橘色": "orange"}
SHAPE_WORDS = {"圓形": "circles", "三角形": "triangles", "線條": "short lines"}
LAYOUT_WORDS = {
    "左側留白": "open space for a title on the left",
    "右側留白": "open space for a title on the right",
    "均衡分布": "elements balanced on both sides",
}


def make_dataset(output: Path, seed: int = 25000000) -> dict:
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"輸出目錄不是空的，為避免覆寫而停止：{output}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format_version": 1,
        "description": "Original procedural geometric backgrounds for presentation style LoRA",
        "source": "scripts/create_dataset.py and scripts/create_lora_dataset.py; project-generated artwork",
        "image_size": 512,
        "base_seed": seed,
        "splits": {},
    }
    seen: set[str] = set()
    index = 0
    for split, repetitions in (("train", 3), ("validation", 1), ("test", 1)):
        directory = output / split
        directory.mkdir(parents=True, exist_ok=False)
        rows = []
        for color, shape, layout in itertools.product(COLORS, SHAPES, LAYOUTS):
            for _ in range(repetitions):
                image_seed = seed + index
                name = f"{len(rows):04d}.png"
                image_path = directory / name
                make_image(color, shape, layout, image_seed, size=512).save(image_path, format="PNG", compress_level=3)
                digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                if digest in seen:
                    raise RuntimeError(f"Duplicated image: {image_path}")
                seen.add(digest)
                caption = (
                    f"minimal flat vector presentation background, {COLOR_WORDS[color]} background, "
                    f"{SHAPE_WORDS[shape]}, {LAYOUT_WORDS[layout]}, no text"
                )
                rows.append({"file_name": name, "text": caption, "color": color, "shape": shape,
                             "layout": layout, "seed": image_seed, "sha256": digest})
                index += 1
        with (directory / "metadata.jsonl").open("w", encoding="utf-8", newline="\n") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest["splits"][split] = {"images": len(rows), "per_condition": repetitions}
        print(f"{split}: {len(rows)} 張", flush=True)
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="製作原創且有標註的 LoRA 風格資料")
    parser.add_argument("--output", type=Path, default=Path("data/lora"))
    parser.add_argument("--seed", type=int, default=25000000)
    args = parser.parse_args()
    print(json.dumps(make_dataset(args.output, args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
