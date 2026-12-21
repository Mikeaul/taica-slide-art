"""Create reproducible, original vector-program training and evaluation data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from vector_art.catalog import MAX_SHAPES, ROLES, SUBJECTS, TYPES, make_template


def make_sample(subject: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    variation = rng.uniform(-1, 1, size=3).astype(np.float32)
    dx, dy, size = float(variation[0]) * .025, float(variation[1]) * .025, .91 + float(variation[2]) * .07
    kind = np.zeros(MAX_SHAPES, dtype=np.uint8)
    fill = np.zeros(MAX_SHAPES, dtype=np.uint8)
    stroke = np.zeros(MAX_SHAPES, dtype=np.uint8)
    coords = np.zeros((MAX_SHAPES, 8), dtype=np.float32)
    coord_mask = np.zeros((MAX_SHAPES, 8), dtype=np.uint8)
    widths = np.zeros(MAX_SHAPES, dtype=np.float32)
    for index, shape in enumerate(make_template(subject)):
        kind[index], fill[index], stroke[index] = TYPES.index(shape["type"]), ROLES.index(shape["fill"]), ROLES.index(shape["stroke"])
        for point_index, value in enumerate(shape["points"]):
            offset = dx if point_index % 2 == 0 else dy
            coords[index, point_index] = max(0., min(1., .5 + (value - .5) * size + offset))
            coord_mask[index, point_index] = 1
        widths[index] = shape["width"] * size
    return {"subject": SUBJECTS.index(subject), "seed": seed, "variation": variation, "kind": kind,
            "fill": fill, "stroke": stroke, "coords": coords, "coord_mask": coord_mask, "width": widths}


def build_dataset(output: Path, counts: dict[str, int], seed: int) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("資料輸出目錄不是空的，請指定新目錄以保留舊資料。")
    if any(count <= 0 for count in counts.values()):
        raise ValueError("每類物件在各切分都至少需要一筆資料。")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"format_version": 1, "description": "Original procedural vector programs for closed-vocabulary icons",
                "subjects": list(SUBJECTS), "primitive_types": list(TYPES), "color_roles": list(ROLES),
                "base_seed": seed, "samples_per_subject": counts, "splits": {},
                "limitation": "Split variations use the same hand-authored object programs; they are not novel object classes."}
    sequence = 0
    for split, count in counts.items():
        examples = []
        for subject in SUBJECTS:
            for _ in range(count):
                examples.append(make_sample(subject, seed + sequence))
                sequence += 1
        arrays = {key: np.asarray([row[key] for row in examples]) for key in examples[0]}
        path = output / f"{split}.npz"
        np.savez_compressed(path, **arrays)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest["splits"][split] = {"samples": len(examples), "file": path.name, "sha256": digest}
        print(f"{split}: {len(examples)} samples", flush=True)
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="建立原創向量物件程式資料集")
    parser.add_argument("--output", type=Path, default=Path("data/vector"))
    parser.add_argument("--seed", type=int, default=84000000)
    parser.add_argument("--train-per-subject", type=int, default=400)
    parser.add_argument("--validation-per-subject", type=int, default=80)
    parser.add_argument("--test-per-subject", type=int, default=80)
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.output, {"train": args.train_per_subject, "validation": args.validation_per_subject,
                                               "test": args.test_per_subject}, args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
