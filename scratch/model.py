"""Small text-conditioned U-Net built from randomly initialized PyTorch layers.

The architecture uses standard residual blocks, timestep embeddings, and a
cross-attention layer. No pretrained text encoder or image weights are used.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def timestep_embedding(timesteps: torch.Tensor, width: int) -> torch.Tensor:
    half = width // 2
    frequencies = torch.exp(
        -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=timesteps.device) / max(half - 1, 1)
    )
    values = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
    result = torch.cat((values.sin(), values.cos()), dim=1)
    return F.pad(result, (0, width - result.shape[1]))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, condition_width: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.condition = nn.Sequential(nn.SiLU(), nn.Linear(condition_width, out_channels * 2))
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, image: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(F.silu(self.norm1(image)))
        scale, shift = self.condition(condition).chunk(2, dim=1)
        hidden = self.norm2(hidden) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        hidden = self.conv2(F.silu(hidden))
        return hidden + self.skip(image)


class TextConditionedUNet(nn.Module):
    """64×64 RGB denoiser conditioned on a short character sequence."""

    def __init__(self, vocab_size: int, max_length: int = 24, width: int = 32, text_width: int = 128) -> None:
        super().__init__()
        if width % 8 or text_width % 4:
            raise ValueError("width must be divisible by 8; text_width by 4")
        self.config = {"vocab_size": vocab_size, "max_length": max_length, "width": width, "text_width": text_width}
        self.token_embedding = nn.Embedding(vocab_size, text_width, padding_idx=0)
        self.position_embedding = nn.Embedding(max_length, text_width)
        self.text_projection = nn.Sequential(nn.Linear(text_width, text_width), nn.SiLU(), nn.Linear(text_width, text_width))
        self.time_projection = nn.Sequential(nn.Linear(text_width, text_width * 2), nn.SiLU(), nn.Linear(text_width * 2, text_width))

        self.input = nn.Conv2d(3, width, 3, padding=1)
        self.down1 = ResidualBlock(width, width, text_width)
        self.downsample1 = nn.Conv2d(width, width * 2, 3, stride=2, padding=1)
        self.down2 = ResidualBlock(width * 2, width * 2, text_width)
        self.downsample2 = nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1)
        self.middle1 = ResidualBlock(width * 4, width * 4, text_width)
        self.context_to_image = nn.Linear(text_width, width * 4)
        self.attention_norm = nn.LayerNorm(width * 4)
        self.attention = nn.MultiheadAttention(width * 4, num_heads=4, batch_first=True)
        self.middle2 = ResidualBlock(width * 4, width * 4, text_width)
        self.upsample2 = nn.Conv2d(width * 4, width * 2, 3, padding=1)
        self.up2 = ResidualBlock(width * 4, width * 2, text_width)
        self.upsample1 = nn.Conv2d(width * 2, width, 3, padding=1)
        self.up1 = ResidualBlock(width * 2, width, text_width)
        self.output = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, 3, 3, padding=1))

    def forward(self, image: torch.Tensor, timesteps: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(token_ids.shape[1], device=token_ids.device).unsqueeze(0)
        mask = token_ids.ne(0)
        text = self.token_embedding(token_ids) + self.position_embedding(positions)
        pooled_text = (text * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        condition = self.time_projection(timestep_embedding(timesteps, self.config["text_width"])) + self.text_projection(pooled_text)

        skip1 = self.down1(self.input(image), condition)
        skip2 = self.down2(self.downsample1(skip1), condition)
        hidden = self.middle1(self.downsample2(skip2), condition)
        batch, channels, height, width = hidden.shape
        query = hidden.flatten(2).transpose(1, 2)
        context = self.context_to_image(text)
        attention, _ = self.attention(self.attention_norm(query), context, context, key_padding_mask=~mask, need_weights=False)
        hidden = (query + attention).transpose(1, 2).reshape(batch, channels, height, width)
        hidden = self.middle2(hidden, condition)
        hidden = self.upsample2(F.interpolate(hidden, scale_factor=2, mode="nearest"))
        hidden = self.up2(torch.cat((hidden, skip2), dim=1), condition)
        hidden = self.upsample1(F.interpolate(hidden, scale_factor=2, mode="nearest"))
        hidden = self.up1(torch.cat((hidden, skip1), dim=1), condition)
        return self.output(hidden)
