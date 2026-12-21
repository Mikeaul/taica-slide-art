"""Load the trained vector network and decode its predicted drawing program."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from vector_art.catalog import ROLES, SUBJECTS, TYPES
from vector_art.model import VectorGenerator


def decode(kind, fill, stroke, coords, width) -> list[dict]:
    result = []
    for index, label in enumerate(kind):
        shape_type = TYPES[int(label)]
        if shape_type == "pad":
            continue
        result.append({"type": shape_type, "fill": ROLES[int(fill[index])], "stroke": ROLES[int(stroke[index])],
                       "points": [float(value) for value in coords[index]], "width": float(width[index])})
    return result


def load_model(path: Path) -> tuple[VectorGenerator, dict]:
    if not path.is_file():
        raise FileNotFoundError("找不到自製向量模型，請先執行 scripts.train_vector。")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["subjects"] != list(SUBJECTS) or checkpoint["types"] != list(TYPES) or checkpoint["roles"] != list(ROLES):
        raise ValueError("向量模型的物件或圖形詞彙與目前程式不一致。")
    model = VectorGenerator(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


@torch.inference_mode()
def generate(model: VectorGenerator, subject: str, seed: int) -> list[dict]:
    if subject not in SUBJECTS:
        raise ValueError("此自製向量模型尚未訓練這個物件。")
    variation = np.random.default_rng(seed).uniform(-1, 1, size=3).astype(np.float32)
    output = model(torch.tensor([SUBJECTS.index(subject)]), torch.from_numpy(variation).unsqueeze(0))
    arrays = {key: value[0].detach().cpu().numpy() for key, value in output.items()}
    return decode(arrays["kind"].argmax(-1), arrays["fill"].argmax(-1), arrays["stroke"].argmax(-1),
                  arrays["coords"], arrays["width"])
