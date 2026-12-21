"""A locally trained conditional neural generator for vector primitives."""

from __future__ import annotations

import torch
from torch import nn

from vector_art.catalog import MAX_SHAPES, ROLES, SUBJECTS, TYPES


class VectorGenerator(nn.Module):
    """Predict an entire ordered vector scene from a subject ID and variation."""

    def __init__(self, hidden: int = 384, embedding: int = 64) -> None:
        super().__init__()
        self.config = {"hidden": hidden, "embedding": embedding}
        self.subject_embedding = nn.Embedding(len(SUBJECTS), embedding)
        output_width = MAX_SHAPES * (len(TYPES) + len(ROLES) * 2 + 8 + 1)
        self.network = nn.Sequential(
            nn.Linear(embedding + 3, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, output_width),
        )

    def forward(self, subject: torch.Tensor, variation: torch.Tensor) -> dict[str, torch.Tensor]:
        raw = self.network(torch.cat((self.subject_embedding(subject), variation), dim=-1))
        raw = raw.reshape(-1, MAX_SHAPES, len(TYPES) + len(ROLES) * 2 + 8 + 1)
        sizes = [len(TYPES), len(ROLES), len(ROLES), 8, 1]
        kind, fill, stroke, coords, width = torch.split(raw, sizes, dim=-1)
        return {"kind": kind, "fill": fill, "stroke": stroke,
                "coords": torch.sigmoid(coords), "width": torch.sigmoid(width).squeeze(-1) * 0.10}
