"""Load the project's local JSONL dataset without accessing the network."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from scratch.tokenizer import encode


class CaptionedImages(Dataset):
    def __init__(self, directory: Path, vocabulary: dict[str, int], max_items: int | None = None) -> None:
        self.directory = directory.resolve()
        self.vocabulary = vocabulary
        rows = (self.directory / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
        self.rows = [json.loads(row) for row in rows[:max_items]] if max_items else [json.loads(row) for row in rows]
        if not self.rows:
            raise ValueError(f"Empty dataset: {directory}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.rows[index]
        path = (self.directory / item["file_name"]).resolve()
        if not path.is_relative_to(self.directory):
            raise ValueError("Dataset image path is outside its split")
        with Image.open(path) as image:
            pixels = np.array(image.convert("RGB"), dtype=np.float32, copy=True)
        pixels = torch.from_numpy(pixels).permute(2, 0, 1).div(127.5).sub(1.0)
        tokens = torch.tensor(encode(item["text"], self.vocabulary), dtype=torch.long)
        return pixels, tokens
