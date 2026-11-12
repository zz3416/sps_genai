"""Train the Assignment 4 image models on CIFAR-10."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from helper_lib.advanced_image_models import DiffusionModel, EnergyModel, IMAGE_SHAPE
from helper_lib.advanced_image_sampling import langevin_sample
from .train_gan import available_device


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def diffusion_loss(model, images):
    timestep = torch.randint(model.beta.numel(), (len(images),), device=images.device)
    alpha_bar = model.alpha_bar[timestep, None, None, None]
    noise = torch.randn_like(images)
    noisy = alpha_bar.sqrt() * images + (1 - alpha_bar).sqrt() * noise
    return F.mse_loss(model(noisy, timestep), noise)


class ContrastiveDivergence:
    def __init__(self, device, steps):
        self.buffer = torch.rand(8192, *IMAGE_SHAPE, device=device).mul_(2).sub_(1)
        self.steps = steps

    def __call__(self, model, images):
        batch_size = len(images)
        indices = torch.randperm(len(self.buffer), device=images.device)[:batch_size]
        old_images = self.buffer[indices]
        fresh = torch.rand(batch_size, 1, 1, 1, device=images.device) < 0.05
        start = torch.where(fresh, 2 * torch.rand_like(old_images) - 1, old_images)
        negatives = langevin_sample(model, start, self.steps)
        self.buffer[indices] = negatives

        noisy_real = (images + 0.005 * torch.randn_like(images)).clamp(-1, 1)
        real_energy, negative_energy = model(torch.cat((noisy_real, negatives))).chunk(2)
        regularizer = 0.1 * (real_energy.square().mean() + negative_energy.square().mean())
        return real_energy.mean() - negative_energy.mean() + regularizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("diffusion", "ebm"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--langevin-steps", type=int, default=20)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    epochs = args.epochs if args.epochs is not None else (30 if args.model == "diffusion" else 20)
    if epochs < 1 or not 1 <= args.batch_size <= 8192 or args.langevin_steps < 1:
        parser.error("Use positive epochs and Langevin steps, and batch size from 1 to 8192.")

    torch.manual_seed(args.seed)
    device = available_device() if args.device == "auto" else torch.device(args.device)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    dataset = datasets.CIFAR10(args.data_dir, train=True, download=True, transform=transform)
    batches = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    if args.model == "diffusion":
        model = DiffusionModel()
        objective = diffusion_loss
        optimizer = torch.optim.AdamW(model.to(device).parameters(), lr=3e-4)
    else:
        model = EnergyModel()
        objective = ContrastiveDivergence(device, args.langevin_steps)
        optimizer = torch.optim.Adam(model.to(device).parameters(), lr=1e-4, betas=(0.0, 0.999))

    path = PROJECT_ROOT / "models" / f"{args.model}_cifar10.pth"
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Training {args.model} on {device} with {len(dataset)} CIFAR-10 images", flush=True)
    for epoch in range(epochs):
        total_loss = torch.zeros((), device=device)
        for images, _ in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, images.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 0.1 if args.model == "ebm" else 1.0,
                error_if_nonfinite=True,
            )
            optimizer.step()
            total_loss += loss.detach() * len(images)
        print(f"Epoch {epoch + 1}/{epochs}: loss {total_loss.item() / len(dataset):.4f}", flush=True)

    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as checkpoint:
        temporary_path = Path(checkpoint.name)
        try:
            torch.save(model.cpu().state_dict(), checkpoint)
            checkpoint.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
    print(f"Saved checkpoint to {path}")


if __name__ == "__main__":
    main()
