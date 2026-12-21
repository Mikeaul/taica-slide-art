"""Validate the object data, including split isolation and a visual sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scratch.schema import OBJECTS
from scripts.validate_dataset import contact_sheet, validate


def main() -> None:
    parser = argparse.ArgumentParser(description="檢查原創物件資料集")
    parser.add_argument("--data", type=Path, default=Path("data/objects"))
    parser.add_argument("--geometry-data", type=Path, default=Path("data/scratch"))
    parser.add_argument("--evidence", type=Path, default=Path("evidence"))
    args = parser.parse_args()
    report, previews = validate(args.data, OBJECTS)
    if (args.geometry_data / "manifest.json").is_file():
        # Both datasets are mixed for training; check that no geometry image
        # or seed is reused by any object split.
        def values(root: Path) -> tuple[set[int], set[str]]:
            seeds: set[int] = set()
            hashes: set[str] = set()
            for split in ("train", "validation", "test"):
                for line in (root / split / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    seeds.add(row["seed"])
                    hashes.add(row["sha256"])
            return seeds, hashes

        object_seeds, object_hashes = values(args.data)
        geometry_seeds, geometry_hashes = values(args.geometry_data)
        report["cross_dataset_seed_overlap"] = len(object_seeds & geometry_seeds)
        report["cross_dataset_hash_overlap"] = len(object_hashes & geometry_hashes)
        if report["cross_dataset_seed_overlap"] or report["cross_dataset_hash_overlap"]:
            report["errors"].append("Object and geometry datasets overlap in seeds or image hashes")
            report["valid"] = False
    args.evidence.mkdir(parents=True, exist_ok=True)
    (args.evidence / "object_dataset_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if len(previews) == 27:
        contact_sheet(previews, args.evidence / "object_dataset_contact_sheet.png")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
