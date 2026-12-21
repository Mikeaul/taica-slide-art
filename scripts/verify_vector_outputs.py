"""Exercise real vector-model PNG/SVG exports and presentation layouts."""

from __future__ import annotations

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from backend import MODE_VECTOR, LocalImageEngine


def main() -> None:
    engine = LocalImageEngine()
    cases = (
        ("透明圖示 1024 × 1024", "藍色 相機 均衡分布", "transparent", (1024, 1024)),
        ("簡報橫式 1920 × 1080", "藍色 相機 右側留白", "right_blank", (1920, 1080)),
        ("海報直式 1080 × 1920", "橘色 禮物 左側留白", "left_blank", (1080, 1920)),
        ("A4 直式 2480 × 3508（300 DPI）", "綠色 盆栽 右側留白", "a4", (2480, 3508)),
    )
    results = []
    for dimensions, prompt, purpose, expected in cases:
        prepared = engine.prepare(MODE_VECTOR, prompt, "中文")
        preview, png, svg, metadata, info = engine.generate(MODE_VECTOR, prompt, prepared, 42, 30, 1.0, dimensions)
        with Image.open(png) as opened:
            opened.load()
            image = opened.copy()
            png_info = dict(opened.info)
        if image.size != expected:
            raise AssertionError(f"PNG size mismatch: {dimensions}")
        root = ET.parse(svg).getroot()
        if root.tag != "{http://www.w3.org/2000/svg}svg" or (int(root.attrib["width"]), int(root.attrib["height"])) != expected:
            raise AssertionError(f"SVG size mismatch: {dimensions}")
        allowed = {"svg", "rect", "ellipse", "line", "polygon"}
        if any(element.tag.rsplit("}", 1)[-1] not in allowed or any("href" in key.lower() for key in element.attrib)
               for element in root.iter()):
            raise AssertionError("Unexpected SVG tag or external reference")
        pixels = np.asarray(image)
        if purpose == "transparent":
            if image.mode != "RGBA" or pixels[0, 0, 3] != 0 or not np.any(pixels[:, :, 3] > 0):
                raise AssertionError("Transparent output is not transparent or is empty")
            mask = pixels[:, :, 3] > 0
        else:
            mask = np.any(pixels[:, :, :3] != (246, 248, 252), axis=2)
        ys, xs = np.where(mask)
        if len(xs) == 0:
            raise AssertionError("Model output is empty")
        bounding_box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        if purpose == "right_blank" and int(xs.max()) >= expected[0] // 2:
            raise AssertionError("The right half should be blank for the slide example")
        if purpose == "left_blank" and int(xs.min()) <= expected[0] // 2:
            raise AssertionError("The left half should be blank for the poster example")
        dpi = png_info.get("dpi")
        if purpose == "a4" and (not dpi or abs(dpi[0] - 300) > 1 or abs(dpi[1] - 300) > 1):
            raise AssertionError("A4 PNG is missing its 300 DPI metadata")
        results.append({"prompt": prompt, "preset": dimensions, "png": png.relative_to(engine.root).as_posix(),
                        "svg": svg.relative_to(engine.root).as_posix(), "metadata": metadata.relative_to(engine.root).as_posix(),
                        "size": list(image.size), "mode": image.mode,
                        "dpi": dpi, "foreground_bbox": bounding_box, "preview_size": list(preview.size),
                        "svg_allowed_tags_only": True, "seed": info["seed"]})
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    report = {"passed": True, "cases": results,
              "scope": "Checks output structure, transparency, pixel size, DPI metadata and blank-side geometry; not artistic quality or physical printer calibration."}
    path = Path("evidence/vector_output_validation.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
