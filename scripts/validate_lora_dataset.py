"""Check self-produced LoRA artwork, captions, and independent splits."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from scratch.schema import COLORS, LAYOUTS, SHAPES
from scripts.create_lora_dataset import COLOR_WORDS, LAYOUT_WORDS, SHAPE_WORDS


def main() -> None:
    parser = argparse.ArgumentParser(description="驗證 LoRA 圖文資料與資料切分")
    parser.add_argument("--data", type=Path, default=Path("data/lora"))
    parser.add_argument("--report", type=Path, default=Path("evidence/lora_dataset_validation.json"))
    args = parser.parse_args()
    root = args.data.resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    conditions = set(itertools.product(COLORS, SHAPES, LAYOUTS))
    seen_seeds: set[int] = set()
    seen_hashes: set[str] = set()
    result = {"valid": True, "splits": {}, "errors": []}
    for split in ("train", "validation", "test"):
        directory = root / split
        counter: Counter = Counter()
        for line_number, line in enumerate((directory / "metadata.jsonl").read_text(encoding="utf-8").splitlines(), 1):
            try:
                row = json.loads(line)
                condition = row["color"], row["shape"], row["layout"]
                if condition not in conditions:
                    raise ValueError("unsupported condition")
                expected = (COLOR_WORDS[row["color"]], SHAPE_WORDS[row["shape"]], LAYOUT_WORDS[row["layout"]])
                if any(part not in row["text"] for part in expected):
                    raise ValueError("caption does not match condition")
                path = (directory / row["file_name"]).resolve()
                if not path.is_relative_to(directory) or not path.is_file():
                    raise ValueError("invalid image path")
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest != row["sha256"] or digest in seen_hashes or row["seed"] in seen_seeds:
                    raise ValueError("duplicate or mismatched image or seed")
                with Image.open(path) as image:
                    if image.size != (512, 512) or image.mode != "RGB":
                        raise ValueError("unexpected image size or mode")
                    image.verify()
                seen_hashes.add(digest)
                seen_seeds.add(row["seed"])
                counter[condition] += 1
            except (ValueError, OSError, KeyError, TypeError) as exc:
                result["errors"].append(f"{split} line {line_number}: {exc}")
        expected_count = manifest["splits"][split]["per_condition"]
        if set(counter) != conditions or any(counter[condition] != expected_count for condition in conditions):
            result["errors"].append(f"{split}: condition counts do not match manifest")
        result["splits"][split] = {"images_checked": sum(counter.values()), "conditions": len(counter)}
    result["valid"] = not result["errors"]
    result["unique_images"] = len(seen_hashes)
    result["unique_seeds"] = len(seen_seeds)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
