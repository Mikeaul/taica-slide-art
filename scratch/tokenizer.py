"""A tiny, project-trained concept vocabulary for constrained Chinese prompts."""

from __future__ import annotations

import re

from scratch.schema import COLORS, LAYOUTS, OBJECTS, SHAPES, canonical_prompt

PAD = "<pad>"
UNKNOWN = "<unk>"
NULL = "<null>"
MAX_LENGTH = 24


def make_vocabulary() -> dict[str, int]:
    # Each known concept has a distinct learned embedding. This preserves the
    # constrained text interface while making the three conditions explicit.
    # Append new concepts after old tokens so prior checkpoint IDs stay valid.
    tokens = [PAD, UNKNOWN, NULL, *COLORS.keys(), *SHAPES, *LAYOUTS, *OBJECTS]
    return {token: index for index, token in enumerate(tokens)}


def encode(text: str, vocabulary: dict[str, int], max_length: int = MAX_LENGTH) -> list[int]:
    # Older experimental checkpoints used characters; retain read support so
    # before/after comparisons remain reproducible.
    pieces = text.split() if NULL in vocabulary else list(text)
    ids = [vocabulary.get(piece, vocabulary[UNKNOWN]) for piece in pieces]
    if len(ids) > max_length:
        raise ValueError("描述過長，請縮短後再試。")
    if vocabulary[UNKNOWN] in ids:
        raise ValueError("描述包含此模型權重尚未訓練過的詞彙。")
    return ids + [vocabulary[PAD]] * (max_length - len(ids))


ALIASES: dict[str, dict[str, str]] = {
    "color": {
        "藍色": "藍色", "蓝色": "藍色", "藍": "藍色", "蓝": "藍色",
        "綠色": "綠色", "绿色": "綠色", "綠": "綠色", "绿": "綠色",
        "橘色": "橘色", "橙色": "橘色", "橘": "橘色", "橙": "橘色",
    },
    "shape": {
        "圓形": "圓形", "圆形": "圓形", "圓圈": "圓形", "圆圈": "圓形",
        "三角形": "三角形", "三角": "三角形", "線條": "線條", "线条": "線條",
        "咖啡杯": "杯子", "茶杯": "杯子", "水杯": "杯子", "杯子": "杯子",
        "書本": "書本", "书本": "書本", "書籍": "書本", "书籍": "書本",
        "盆栽": "盆栽", "盆景": "盆栽", "盆栽植物": "盆栽",
    },
    "layout": {
        "左側留白": "左側留白", "左边留白": "左側留白", "左邊留白": "左側留白", "左留白": "左側留白",
        "右側留白": "右側留白", "右边留白": "右側留白", "右邊留白": "右側留白", "右留白": "右側留白",
        "均衡分布": "均衡分布", "平均分布": "均衡分布", "均勻分布": "均衡分布", "均匀分布": "均衡分布",
    },
}
_LOOKUP = {alias: (kind, canonical) for kind, items in ALIASES.items() for alias, canonical in items.items()}
_ALIASES_PATTERN = re.compile("|".join(re.escape(alias) for alias in sorted(_LOOKUP, key=len, reverse=True)))
_FILLER_PATTERN = re.compile(r"簡報背景|简报背景|簡報配圖|简报配图|一張圖片|一张图片|一張|一张|背景圖|背景图|請生成|请生成|請畫|请画|生成|製作|制作|背景|圖片|图片|圖案|图案|以及|還有|还有|和|與|与|的|是")
_PUNCTUATION = re.compile(r"[\s,，、。.!！:：;；/／\-]+")


def normalize_prompt(text: str) -> str:
    """Require exactly one supported color, subject, and layout.

    Unrecognized material is rejected instead of silently pretending it was
    understood, even if the supported words were also present.
    """
    if not text.strip():
        raise ValueError("請輸入顏色、圖形或物件，以及留白方式。")
    found: dict[str, set[str]] = {"color": set(), "shape": set(), "layout": set()}
    for match in _ALIASES_PATTERN.finditer(text):
        kind, canonical = _LOOKUP[match.group()]
        found[kind].add(canonical)
    for kind, label in (("color", "顏色"), ("shape", "圖形或物件"), ("layout", "留白方式")):
        if len(found[kind]) != 1:
            raise ValueError(f"請指定一種明確的{label}；可參考介面上的支援詞彙。")
    remainder = _ALIASES_PATTERN.sub("", text)
    remainder = _FILLER_PATTERN.sub("", remainder)
    remainder = _PUNCTUATION.sub("", remainder)
    if remainder:
        raise ValueError(f"自訓模型尚不支援「{remainder}」，請只使用列出的條件。")
    color = next(iter(found["color"]))
    shape = next(iter(found["shape"]))
    layout = next(iter(found["layout"]))
    return canonical_prompt(color, shape, layout)
