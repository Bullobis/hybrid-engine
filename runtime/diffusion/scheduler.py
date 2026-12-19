"""EulerDiscreteScheduler (diffusers) for epsilon-predicted latent diffusion."""
from __future__ import annotations

import numpy as np


class EulerDiscrete:
    def __init__(self, num_train_timesteps: int = 1000, beta_start: float = 0.00085, beta_end: float = 0.012,
                 steps_offset: int = 1, prediction_type: str = "epsilon"):
        self.num_train_timesteps = num_train_timesteps
        self.steps_offset = steps_offset
        self.prediction_type = prediction_type
        betas = np.linspace(beta_start ** 0.5, beta_end ** 0.5, num_train_timesteps, dtype=np.float64) ** 2
        alphas_cumprod = np.cumprod(1.0 - betas)
        self.sigmas_train = np.sqrt((1.0 - alphas_cumprod) / alphas_cumprod)
        self.timesteps = None
        self.sigmas = None

    def set_timesteps(self, num_inference_steps: int):
        # timestep_spacing = "trailing"  (diffusers EulerDiscreteScheduler.set_timesteps)
        step_ratio = self.num_train_timesteps / num_inference_steps
        timesteps = np.round(np.arange(self.num_train_timesteps, 0, -step_ratio)).astype(np.int64) - 1
        sigmas = np.interp(timesteps, np.arange(0, len(self.sigmas_train)), self.sigmas_train)
        self.timesteps = timesteps
        self.sigmas = np.concatenate([sigmas, [0.0]]).astype(np.float32)
        return self.timesteps

    @property
    def init_noise_sigma(self) -> float:
        return float(self.sigmas.max())

    def scale_model_input(self, sample: np.ndarray, step: int) -> np.ndarray:
        return sample / np.sqrt(self.sigmas[step] ** 2 + 1.0)

    def step(self, eps: np.ndarray, step: int, sample: np.ndarray) -> np.ndarray:
        sigma = float(self.sigmas[step])
        sigma_next = float(self.sigmas[step + 1])
        if self.prediction_type == "epsilon":
            x0 = sample - sigma * eps
        elif self.prediction_type == "v_prediction":
            x0 = (sample - sigma * eps) / np.sqrt(sigma ** 2 + 1.0)
            eps = (sigma * eps + sample) / np.sqrt(sigma ** 2 + 1.0)
        else:
            raise ValueError(self.prediction_type)
        derivative = (sample - x0) / sigma if sigma > 0 else eps
        return (sample + derivative * (sigma_next - sigma)).astype(np.float32)