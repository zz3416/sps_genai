"""Sampling loops for the CIFAR-10 image models."""

import torch

from .advanced_image_models import IMAGE_SHAPE


@torch.no_grad()
def sample_diffusion(model, num_samples):
    """Start with Gaussian noise and run the reverse DDPM process."""
    device = model.beta.device
    images = torch.randn(num_samples, *IMAGE_SHAPE, device=device)
    for step in reversed(range(model.beta.numel())):
        timestep = torch.full((num_samples,), step, device=device, dtype=torch.long)
        noise = model(images, timestep)
        alpha_bar = model.alpha_bar[step]
        clean = ((images - (1 - alpha_bar).sqrt() * noise) / alpha_bar.sqrt()).clamp(-1, 1)
        if step == 0:
            return clean

        previous = model.alpha_bar[step - 1]
        beta = model.beta[step]
        variance = beta * (1 - previous) / (1 - alpha_bar)
        mean = (
            previous.sqrt() * beta * clean
            + (1 - beta).sqrt() * (1 - previous) * images
        ) / (1 - alpha_bar)
        images = mean + variance.sqrt() * torch.randn_like(images)


@torch.no_grad()
def langevin_sample(model, images, steps, step_size=10.0, noise_std=0.005):
    """Lower the energy by updating the input pixels with the model held fixed."""
    images = images.detach()
    for _ in range(steps):
        images = (images + noise_std * torch.randn_like(images)).clamp(-1, 1)
        with torch.enable_grad():
            images.requires_grad_(True)
            gradient, = torch.autograd.grad(model(images).sum(), images)
        images = (images - step_size * gradient.clamp(-0.03, 0.03)).clamp(-1, 1)
    return images
