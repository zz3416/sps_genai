"""Serve trained diffusion and energy models from local checkpoints."""

from functools import lru_cache
from pathlib import Path

import torch

from helper_lib.advanced_image_models import DiffusionModel, EnergyModel, IMAGE_SHAPE
from helper_lib.advanced_image_sampling import langevin_sample, sample_diffusion
from helper_lib.generator import samples_to_png


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_TYPES = {"diffusion": DiffusionModel, "ebm": EnergyModel}


@lru_cache(maxsize=2)
def load_image_model(method):
    path = MODELS_DIR / f"{method}_cifar10.pth"
    try:
        weights = torch.load(path, map_location="cpu", weights_only=True)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Missing {path.name}. Run uv run python -m app.train_advanced_images {method}."
        ) from error
    model = MODEL_TYPES[method]()
    model.load_state_dict(weights)
    return model.eval().requires_grad_(False)


def generate_cifar_images(method, num_samples):
    model = load_image_model(method)
    if method == "diffusion":
        samples = sample_diffusion(model, num_samples)
    else:
        initial = torch.rand(num_samples, *IMAGE_SHAPE).mul_(2).sub_(1)
        samples = langevin_sample(model, initial, steps=200)
    return samples_to_png(samples.add(1).div(2).clamp(0, 1))
