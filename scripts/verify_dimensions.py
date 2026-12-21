"""Exercise LoRA inference at the two non-square sizes offered by the UI."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

from PIL import Image

from backend import DIMENSIONS, MODE_LORA, LocalImageEngine


def main() -> None:
    engine = LocalImageEngine(ROOT)
    prompt = "minimal blue geometric presentation background with circles and clear space for a title"
    results = []
    for choice in ("橫式 768 × 432", "直式 432 × 768"):
        image, image_path, _, metadata_path, info = engine.generate(MODE_LORA, prompt, prompt, 42, 10, 7.5, choice)
        with Image.open(image_path) as saved:
            actual_size = list(saved.size)
        expected_size = list(DIMENSIONS[choice])
        results.append({"choice": choice, "expected": expected_size, "actual": actual_size,
                        "passed": actual_size == expected_size == list(image.size),
                        "image": image_path.relative_to(ROOT).as_posix(), "metadata": metadata_path.relative_to(ROOT).as_posix(),
                        "elapsed_seconds": info["elapsed_seconds"]})
        print(f"{choice}: {actual_size}", flush=True)
    report = {"passed": all(result["passed"] for result in results), "results": results}
    path = ROOT / "evidence/dimension_test.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
