"""Check vector-data provenance, split isolation, balance, and a visual sample."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vector_art.catalog import MAX_SHAPES, SUBJECTS
from vector_art.inference import decode
from vector_art.render import render_png


def validate(root: Path, evidence: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    seen_seeds: set[int] = set()
    report = {"valid": True, "splits": {}, "errors": [], "subjects": len(SUBJECTS)}
    previews = []
    for split in ("train", "validation", "test"):
        entry = manifest["splits"][split]
        path = root / entry["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            report["errors"].append(f"{split}: checksum mismatch")
        with np.load(path, allow_pickle=False) as arrays:
            n = len(arrays["subject"])
            if n != entry["samples"] or arrays["coords"].shape != (n, MAX_SHAPES, 8):
                report["errors"].append(f"{split}: unexpected shape or count")
            seeds = set(int(value) for value in arrays["seed"])
            if len(seeds) != n or seen_seeds.intersection(seeds):
                report["errors"].append(f"{split}: repeated seed within or across splits")
            seen_seeds.update(seeds)
            counts = Counter(int(value) for value in arrays["subject"])
            if set(counts) != set(range(len(SUBJECTS))) or any(value != manifest["samples_per_subject"][split] for value in counts.values()):
                report["errors"].append(f"{split}: unbalanced subjects")
            if not np.isfinite(arrays["coords"]).all() or np.any(arrays["coords"] < 0) or np.any(arrays["coords"] > 1):
                report["errors"].append(f"{split}: invalid coordinates")
            report["splits"][split] = {"samples": n, "subjects": len(counts), "unique_seeds": len(seeds)}
            if split == "train":
                for subject_index in range(len(SUBJECTS)):
                    index = int(np.flatnonzero(arrays["subject"] == subject_index)[0])
                    shapes = decode(arrays["kind"][index], arrays["fill"][index], arrays["stroke"][index],
                                    arrays["coords"][index], arrays["width"][index])
                    previews.append(render_png(shapes, "藍色", 160, 160, "均衡分布", False))
    report["unique_seeds"] = len(seen_seeds)
    report["valid"] = not report["errors"]
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "vector_dataset_validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if len(previews) == len(SUBJECTS):
        font_path = Path("C:/Windows/Fonts/msjh.ttc")
        font = ImageFont.truetype(str(font_path), 16) if font_path.exists() else ImageFont.load_default()
        sheet = Image.new("RGB", (5 * 180, 4 * 192), "white")
        draw = ImageDraw.Draw(sheet)
        for index, image in enumerate(previews):
            x, y = (index % 5) * 180, (index // 5) * 192
            sheet.paste(image, (x + 10, y + 3))
            draw.text((x + 10, y + 165), SUBJECTS[index], fill="black", font=font)
        sheet.save(evidence / "vector_dataset_contact_sheet.png")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="驗證向量物件資料集")
    parser.add_argument("--data", type=Path, default=Path("data/vector"))
    parser.add_argument("--evidence", type=Path, default=Path("evidence"))
    args = parser.parse_args()
    report = validate(args.data, args.evidence)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
