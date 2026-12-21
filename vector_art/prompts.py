"""Strict, closed-vocabulary Chinese prompts for the vector model."""

from __future__ import annotations

import re

from vector_art.catalog import SUBJECTS

THEMES = {
    "藍色": ("#377AC2", "#DDECF9"),
    "綠色": ("#368D6D", "#DDEFE7"),
    "橘色": ("#DA7C36", "#FBE9D8"),
    "紫色": ("#8263BD", "#ECE5F8"),
    "紅色": ("#D45A61", "#FAE1E1"),
    "灰色": ("#64748B", "#E8EDF2"),
}
LAYOUTS = ("左側留白", "右側留白", "均衡分布")

ALIASES: dict[str, dict[str, str]] = {
    "subject": {**{item: item for item in SUBJECTS},
        "咖啡杯": "杯子", "茶杯": "杯子", "水杯": "杯子", "书本": "書本", "書籍": "書本",
        "书籍": "書本", "盆景": "盆栽", "盆栽植物": "盆栽", "笔记本电脑": "電腦", "筆記型電腦": "電腦",
        "筆電": "電腦", "电脑": "電腦", "灯泡": "燈泡", "铅笔": "鉛筆", "照相機": "相機",
        "照相机": "相機", "相机": "相機", "礼物": "禮物", "时钟": "時鐘", "钟表": "時鐘",
        "音樂": "音符", "音乐": "音符", "心形": "愛心", "爱心": "愛心", "云朵": "雲朵",
        "齿轮": "齒輪", "放大镜": "放大鏡",
    },
    "color": {**{item: item for item in THEMES}, "蓝色": "藍色", "蓝": "藍色", "藍": "藍色",
              "绿色": "綠色", "绿": "綠色", "綠": "綠色", "橙色": "橘色", "橙": "橘色", "橘": "橘色",
              "紫": "紫色", "红色": "紅色", "红": "紅色", "紅": "紅色", "灰": "灰色"},
    "layout": {**{item: item for item in LAYOUTS}, "左邊留白": "左側留白", "左边留白": "左側留白",
               "右邊留白": "右側留白", "右边留白": "右側留白", "均勻分布": "均衡分布", "均匀分布": "均衡分布"},
}
LOOKUP = {alias: (category, canonical) for category, values in ALIASES.items() for alias, canonical in values.items()}
PATTERN = re.compile("|".join(re.escape(alias) for alias in sorted(LOOKUP, key=len, reverse=True)))
FILLER = re.compile(r"透明背景|簡報配圖|简报配图|海報配圖|海报配图|一個圖示|一个图标|圖示|图标|插畫|插画|請生成|请生成|請畫|请画|幫我|帮我|生成|製作|制作|一個|一个|一張|一张|的")
PUNCTUATION = re.compile(r"[\s,，、。.!！:：;；/／\-]+")


def normalize_prompt(text: str) -> str:
    if not text.strip():
        raise ValueError("請輸入一個支援的物件，例如：藍色 相機 右側留白。")
    found = {"subject": set(), "color": set(), "layout": set()}
    for match in PATTERN.finditer(text):
        category, canonical = LOOKUP[match.group()]
        found[category].add(canonical)
    if len(found["subject"]) != 1:
        raise ValueError("請指定一種支援的物件；可參考介面中的 20 種物件清單。")
    if len(found["color"]) > 1 or len(found["layout"]) > 1:
        raise ValueError("請只指定一種主色及一種留白方式。")
    remainder = PUNCTUATION.sub("", FILLER.sub("", PATTERN.sub("", text)))
    if remainder:
        raise ValueError(f"自製向量模型尚不支援「{remainder}」，請使用列出的物件與條件。")
    color = next(iter(found["color"])) if found["color"] else "藍色"
    subject = next(iter(found["subject"]))
    layout = next(iter(found["layout"])) if found["layout"] else "均衡分布"
    return f"{color} {subject} {layout}"


def parse_canonical(text: str) -> tuple[str, str, str]:
    color, subject, layout = normalize_prompt(text).split()
    return color, subject, layout
