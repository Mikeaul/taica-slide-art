"""Validate generated data and save a contact sheet for human review."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from scratch.schema import COLORS, LAYOUTS, SHAPES, canonical_prompt


def validate(root: Path, subjects: tuple[str, ...] = SHAPES) -> tuple[dict, list[tuple[dict, Path]]]:
    root = root.resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    expected = set(itertools.product(COLORS, subjects, LAYOUTS))
    seen_seeds: set[int] = set()
    seen_hashes: set[str] = set()
    previews: dict[tuple[str, str, str], tuple[dict, Path]] = {}
    result: dict = {"valid": True, "splits": {}, "errors": []}
    for split in ("train", "validation", "test"):
        split_dir = root / split
        counts: Counter = Counter()
        metadata = split_dir / "metadata.jsonl"
        for line_num, line in enumerate(metadata.read_text(encoding="utf-8").splitlines(), 1):
            try:
                row = json.loads(line)
                condition = (row["color"], row["shape"], row["layout"])
                if condition not in expected or row["text"] != canonical_prompt(*condition):
                    raise ValueError("condition or caption mismatch")
                path = (split_dir / row["file_name"]).resolve()
                if not path.is_relative_to(split_dir) or not path.is_file():
                    raise ValueError("image path missing or outside split")
                if row["seed"] in seen_seeds:
                    raise ValueError("duplicate random seed")
                seen_seeds.add(row["seed"])
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest != row["sha256"] or digest in seen_hashes:
                    raise ValueError("invalid or duplicate image hash")
                seen_hashes.add(digest)
                with Image.open(path) as image:
                    if image.size != (manifest["image_size"], manifest["image_size"]) or image.mode != "RGB":
                        raise ValueError("unexpected image size or mode")
                    image.verify()
                counts[condition] += 1
                if split == "train" and condition not in previews:
                    previews[condition] = (row, path)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                result["errors"].append(f"{split} line {line_num}: {exc}")
        per_condition = manifest["samples_per_condition"][split]
        if set(counts) != expected or any(counts[key] != per_condition for key in expected):
            result["errors"].append(f"{split}: unexpected or unbalanced condition counts")
        if sum(counts.values()) != manifest["splits"][split]["images"]:
            result["errors"].append(f"{split}: count differs from manifest")
        result["splits"][split] = {"images_checked": sum(counts.values()), "conditions": len(counts)}
    result["valid"] = not result["errors"]
    result["unique_images"] = len(seen_hashes)
    result["unique_seeds"] = len(seen_seeds)
    ordered = [previews[key] for key in itertools.product(COLORS, subjects, LAYOUTS) if key in previews]
    return result, ordered


def contact_sheet(previews: list[tuple[dict, Path]], path: Path) -> None:
    cell_w, cell_h = 110, 132
    sheet = Image.new("RGB", (9 * cell_w, 3 * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    font_path = Path("C:/Windows/Fonts/msjh.ttc")
    font = ImageFont.truetype(str(font_path), 12) if font_path.exists() else ImageFont.load_default()
    for index, (row, image_path) in enumerate(previews):
        x, y = (index % 9) * cell_w, (index // 9) * cell_h
        with Image.open(image_path) as image:
            sheet.paste(image.resize((96, 96), Image.Resampling.NEAREST), (x + 7, y + 2))
        draw.text((x + 3, y + 99), row["color"] + " " + row["shape"], fill="black", font=font)
        draw.text((x + 3, y + 114), row["layout"], fill="black", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="檢查資料集的檔案、標籤、切分與重複資料")
    parser.add_argument("--data", type=Path, default=Path("data/scratch"))
    parser.add_argument("--evidence", type=Path, default=Path("evidence"))
    args = parser.parse_args()
    report, previews = validate(args.data)
    args.evidence.mkdir(parents=True, exist_ok=True)
    (args.evidence / "dataset_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if len(previews) == 27:
        contact_sheet(previews, args.evidence / "dataset_contact_sheet.png")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
