"""Noise schedule and deterministic DDIM-style sampling for the small model."""

from __future__ import annotations

import torch


class Diffusion:
    def __init__(self, device: torch.device, train_timesteps: int = 1000, prediction_type: str = "epsilon") -> None:
        if prediction_type not in ("epsilon", "v_prediction"):
            raise ValueError("Unsupported prediction type")
        self.device = device
        self.train_timesteps = train_timesteps
        self.prediction_type = prediction_type
        betas = torch.linspace(0.0001, 0.02, train_timesteps, device=device, dtype=torch.float32)
        self.alpha_cumprod = torch.cumprod(1.0 - betas, dim=0)

    def add_noise(self, clean: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha_cumprod[timesteps].view(-1, 1, 1, 1)
        return alpha.sqrt() * clean + (1 - alpha).sqrt() * noise

    def target(self, clean: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        if self.prediction_type == "epsilon":
            return noise
        alpha = self.alpha_cumprod[timesteps].view(-1, 1, 1, 1)
        return alpha.sqrt() * noise - (1 - alpha).sqrt() * clean

    def predict_clean(self, noisy: torch.Tensor, prediction: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha_cumprod[timesteps].view(-1, 1, 1, 1)
        if self.prediction_type == "v_prediction":
            return alpha.sqrt() * noisy - (1 - alpha).sqrt() * prediction
        return (noisy - (1 - alpha).sqrt() * prediction) / alpha.sqrt()

    @torch.inference_mode()
    def sample(self, model: torch.nn.Module, token_ids: torch.Tensor, seed: int, steps: int = 30,
               unconditional_ids: torch.Tensor | None = None, guidance_scale: float = 1.0) -> torch.Tensor:
        if not 1 <= steps <= self.train_timesteps:
            raise ValueError("Invalid number of sampling steps")
        generator = torch.Generator(device=self.device).manual_seed(seed)
        image = torch.randn((token_ids.shape[0], 3, 64, 64), generator=generator, device=self.device)
        schedule = torch.linspace(self.train_timesteps - 1, 0, steps, device=self.device).round().long().unique_consecutive()
        for index, timestep in enumerate(schedule):
            times = timestep.expand(token_ids.shape[0])
            prediction = model(image, times, token_ids)
            if unconditional_ids is not None and guidance_scale != 1.0:
                unconditional = model(image, times, unconditional_ids)
                prediction = unconditional + guidance_scale * (prediction - unconditional)
            alpha = self.alpha_cumprod[timestep]
            if self.prediction_type == "v_prediction":
                original = (alpha.sqrt() * image - (1 - alpha).sqrt() * prediction).clamp(-1, 1)
                predicted_noise = alpha.sqrt() * prediction + (1 - alpha).sqrt() * image
            else:
                predicted_noise = prediction
                original = ((image - (1 - alpha).sqrt() * predicted_noise) / alpha.sqrt()).clamp(-1, 1)
            previous = self.alpha_cumprod[schedule[index + 1]] if index + 1 < len(schedule) else torch.ones_like(alpha)
            image = previous.sqrt() * original + (1 - previous).sqrt() * predicted_noise
        return image.clamp(-1, 1)
