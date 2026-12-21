"""Canonical labels shared by dataset generation, training, and the UI."""

from __future__ import annotations

COLORS: dict[str, tuple[int, int, int]] = {
    "藍色": (36, 95, 171),
    "綠色": (30, 137, 100),
    "橘色": (205, 104, 39),
}
SHAPES = ("圓形", "三角形", "線條")
OBJECTS = ("杯子", "書本", "盆栽")
SUBJECTS = (*SHAPES, *OBJECTS)
LAYOUTS = ("左側留白", "右側留白", "均衡分布")


def canonical_prompt(color: str, shape: str, layout: str) -> str:
    """Return a training prompt in the same form used at inference time."""
    if color not in COLORS or shape not in SUBJECTS or layout not in LAYOUTS:
        raise ValueError("不支援的顏色、圖形／物件或構圖。")
    return f"{color} {shape} {layout}"
