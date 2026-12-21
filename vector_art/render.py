"""Render model-predicted primitives as transparent SVG or high-resolution PNG."""

from __future__ import annotations

import math
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw

from vector_art.catalog import ROLES, TYPES
from vector_art.prompts import THEMES


def role_colors(theme: str) -> dict[str, str | None]:
    primary, light = THEMES[theme]
    return {"none": None, "primary": primary, "light": light, "dark": "#263448",
            "white": "#FFFFFF", "accent": "#F3BE56", "green": "#52A777"}


def geometry(width: int, height: int, layout: str) -> tuple[float, float, float]:
    if layout == "均衡分布":
        size = min(width * .76, height * .70)
        center_x = width * .5
    elif layout in ("左側留白", "右側留白"):
        size = min(width * .44, height * .70)
        center_x = width * (.73 if layout == "左側留白" else .27)
    else:
        raise ValueError("不支援的留白方式。")
    return center_x - size / 2, height * .5 - size / 2, size


def _prepared(shapes: list[dict], theme: str, width: int, height: int, layout: str) -> list[dict]:
    palette = role_colors(theme)
    left, top, size = geometry(width, height, layout)
    result = []
    for shape in shapes:
        kind, fill, stroke = shape["type"], shape["fill"], shape["stroke"]
        if kind == "pad":
            continue
        if kind not in TYPES or fill not in ROLES or stroke not in ROLES:
            raise ValueError("生成向量包含不支援的圖形或顏色。")
        count = 6 if kind == "triangle" else 8 if kind == "quad" else 4
        points = list(shape["points"][:count])
        values = [*points, shape["width"]]
        if len(points) != count or not all(math.isfinite(float(item)) for item in values):
            raise ValueError("生成向量包含無效座標。")
        points = [max(0.0, min(1.0, float(value))) for value in points]
        xy = [left + value * size if index % 2 == 0 else top + value * size
              for index, value in enumerate(points)]
        if kind in ("rect", "roundrect", "ellipse"):
            xy = [min(xy[0], xy[2]), min(xy[1], xy[3]), max(xy[0], xy[2]), max(xy[1], xy[3])]
        result.append({"type": kind, "xy": xy, "fill": palette[fill], "stroke": palette[stroke],
                       "width": max(.5, min(.10, float(shape["width"])) * size), "radius": size * .05})
    return result


def render_svg(shapes: list[dict], theme: str, width: int, height: int, layout: str, transparent: bool) -> str:
    if width <= 0 or height <= 0:
        raise ValueError("圖片尺寸必須大於零。")
    result = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    if not transparent:
        result.append(f'<rect width="{width}" height="{height}" fill="#F6F8FC"/>')
    for item in _prepared(shapes, theme, width, height, layout):
        p = item["xy"]
        fill = escape(item["fill"] or "none")
        stroke = escape(item["stroke"] or "none")
        common = f'fill="{fill}" stroke="{stroke}" stroke-width="{item["width"]:.3f}" stroke-linejoin="round" stroke-linecap="round"'
        if item["type"] in ("rect", "roundrect"):
            radius = f' rx="{item["radius"]:.3f}"' if item["type"] == "roundrect" else ""
            result.append(f'<rect x="{p[0]:.3f}" y="{p[1]:.3f}" width="{p[2]-p[0]:.3f}" height="{p[3]-p[1]:.3f}"{radius} {common}/>')
        elif item["type"] == "ellipse":
            result.append(f'<ellipse cx="{(p[0]+p[2])/2:.3f}" cy="{(p[1]+p[3])/2:.3f}" rx="{(p[2]-p[0])/2:.3f}" ry="{(p[3]-p[1])/2:.3f}" {common}/>')
        elif item["type"] == "line":
            result.append(f'<line x1="{p[0]:.3f}" y1="{p[1]:.3f}" x2="{p[2]:.3f}" y2="{p[3]:.3f}" {common}/>')
        else:
            points = " ".join(f"{p[i]:.3f},{p[i+1]:.3f}" for i in range(0, len(p), 2))
            result.append(f'<polygon points="{points}" {common}/>')
    result.append("</svg>")
    return "\n".join(result) + "\n"


def render_png(shapes: list[dict], theme: str, width: int, height: int, layout: str, transparent: bool) -> Image.Image:
    if width <= 0 or height <= 0:
        raise ValueError("圖片尺寸必須大於零。")
    factor = 2 if width * height <= 3_000_000 else 1
    background = (0, 0, 0, 0) if transparent else (246, 248, 252, 255)
    image = Image.new("RGBA", (width * factor, height * factor), background)
    draw = ImageDraw.Draw(image)
    for item in _prepared(shapes, theme, width * factor, height * factor, layout):
        p, fill, stroke = item["xy"], item["fill"], item["stroke"]
        stroke_width = max(1, round(item["width"]))
        bounds = tuple(round(v) for v in p)
        if item["type"] == "rect":
            draw.rectangle(bounds, fill=fill, outline=stroke, width=stroke_width)
        elif item["type"] == "roundrect":
            draw.rounded_rectangle(bounds, radius=round(item["radius"]), fill=fill, outline=stroke, width=stroke_width)
        elif item["type"] == "ellipse":
            draw.ellipse(bounds, fill=fill, outline=stroke, width=stroke_width)
        elif item["type"] == "line":
            if stroke:
                draw.line(bounds, fill=stroke, width=stroke_width)
                radius = stroke_width / 2
                for x, y in ((bounds[0], bounds[1]), (bounds[2], bounds[3])):
                    draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=stroke)
        else:
            points = [(bounds[i], bounds[i+1]) for i in range(0, len(bounds), 2)]
            if fill:
                draw.polygon(points, fill=fill)
            if stroke:
                draw.line(points + [points[0]], fill=stroke, width=stroke_width, joint="curve")
    if factor != 1:
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    return image if transparent else image.convert("RGB")
