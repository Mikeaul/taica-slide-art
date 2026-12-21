"""Copy checked output examples into an empty shareable evidence folder."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="整理已檢查的向量範例供展示")
    parser.add_argument("--report", type=Path, default=Path("evidence/vector_output_validation.json"))
    parser.add_argument("--output", type=Path, default=Path("evidence/vector_exports"))
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("範例目錄不是空的，請指定新目錄。")
    root = Path.cwd().resolve()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if not report.get("passed") or len(report["cases"]) != 4:
        raise ValueError("請先完成全部四種向量輸出檢查。")
    args.output.mkdir(parents=True, exist_ok=True)
    names = ("icon_camera", "slide_camera", "poster_gift", "a4_plant")
    for name, case in zip(names, report["cases"], strict=True):
        for kind in ("png", "svg"):
            source = (root / case[kind]).resolve()
            if not source.is_relative_to(root / "outputs/vector") or source.suffix.lower() != f".{kind}":
                raise ValueError("來源不在向量輸出資料夾中。")
            shutil.copyfile(source, args.output / f"{name}.{kind}")
    print(f"Saved {len(names) * 2} checked examples to {args.output}")


if __name__ == "__main__":
    main()
