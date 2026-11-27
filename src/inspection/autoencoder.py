"""A convolutional autoencoder as an anomaly detector (Stage 2 baseline).

Why this method: it needs only photos of good products. The network learns to squeeze a good
image through a small bottleneck and rebuild it. On a defect it has never seen, the rebuild looks
like a good product, so the difference between input and rebuild is large where the defect is.

Everything here is written from scratch on purpose (learning stage); Stage 3 compares it with
pretrained features.
"""

import copy
import math
import time
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.transforms.functional import gaussian_blur

from inspection.device import synchronize


def _down(c_in: int, c_out: int) -> nn.Sequential:
    """Halve height and width: a 4 x 4 convolution with stride 2, then batch norm and ReLU.

    Why a strided convolution instead of max pooling: the network learns how to summarise each
    2 x 2 area, instead of always keeping the maximum.
    """
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


def _up(c_in: int, c_out: int) -> nn.Sequential:
    """Double height and width: a 4 x 4 transposed convolution with stride 2 (the mirror image
    of _down), then batch norm and ReLU."""
    return nn.Sequential(
        nn.ConvTranspose2d(c_in, c_out, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class ConvAutoencoder(nn.Module):
    """Encoder: 5 halvings (256 -> 8 pixels), then a 1 x 1 convolution down to the bottleneck.
    Decoder: the same steps in reverse, ending in 3 channels squeezed into [0, 1] by a sigmoid.

    channels: output channels of the 5 encoder steps, e.g. (32, 64, 128, 256, 256).
    latent_channels: channels of the bottleneck. With 256 x 256 inputs the bottleneck is
    8 x 8 x latent_channels numbers; the smaller it is, the less detail can pass through.
    """

    def __init__(self, channels: tuple[int, ...] = (32, 64, 128, 256, 256),
                 latent_channels: int = 32) -> None:
        super().__init__()
        widths = [3, *channels]
        self.encoder = nn.Sequential(
            *[_down(widths[i], widths[i + 1]) for i in range(len(channels))],
            nn.Conv2d(channels[-1], latent_channels, kernel_size=1),  # the bottleneck
        )
        back = [*reversed(channels)]  # e.g. 256, 256, 128, 64, 32
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, back[0], kernel_size=1),
            nn.BatchNorm2d(back[0]),
            nn.ReLU(inplace=True),
            *[_up(back[i], back[i + 1]) for i in range(len(back) - 1)],
            # Last step: no batch norm or ReLU, because the output is an image, not features.
            nn.ConvTranspose2d(back[-1], 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),  # pixel values in [0, 1], like the input
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def to_float(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    """uint8 images (N, 3, H, W) in 0..255 -> float32 on the device in [0, 1]."""
    return images.to(device).float() / 255.0


@torch.no_grad()
def mean_loss(model: nn.Module, images: torch.Tensor, batch_size: int = 32) -> float:
    """Mean squared reconstruction error over images (float, already on the device)."""
    model.eval()
    total = 0.0
    for start in range(0, len(images), batch_size):
        x = images[start:start + batch_size]
        total += F.mse_loss(model(x), x, reduction="sum").item()
    return total / images.numel()


def train_autoencoder(model: nn.Module, train_images: torch.Tensor, val_images: torch.Tensor,
                      device: torch.device, *, epochs: int, patience: int, batch_size: int,
                      learning_rate: float, seed: int,
                      on_epoch: Callable[[dict], None] | None = None) -> tuple[nn.Module, list[dict]]:
    """Train on good images with early stopping on the validation loss.

    train_images, val_images: uint8 (N, 3, H, W). Both are moved to the device once (a few
    hundred MB at most), so no time is spent copying during training.
    Stops when the validation loss has not improved for `patience` epochs, and returns the model
    with the weights of the best epoch, plus one dict per epoch (losses, time).
    """
    model.to(device)
    train_x, val_x = to_float(train_images, device), to_float(val_images, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)  # same shuffling order on every run

    history: list[dict] = []
    best_loss, best_state, epochs_without_gain = math.inf, None, 0
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_x), generator=generator).to(device)
        total = 0.0
        for i in range(0, len(order), batch_size):
            x = train_x[order[i:i + batch_size]]
            loss = F.mse_loss(model(x), x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
        row = {"epoch": epoch, "train_loss": total / len(train_x),
               "val_loss": mean_loss(model, val_x), "seconds": time.perf_counter() - start}
        history.append(row)
        if on_epoch:
            on_epoch(row)
        if row["val_loss"] < best_loss:
            best_loss, epochs_without_gain = row["val_loss"], 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history


@torch.no_grad()
def reconstruct(model: nn.Module, images: torch.Tensor, device: torch.device,
                batch_size: int = 32) -> torch.Tensor:
    """Rebuilt images, float32 on the CPU in [0, 1], same shape as the uint8 input."""
    model.eval()
    out = [model(to_float(images[i:i + batch_size], device)).cpu()
           for i in range(0, len(images), batch_size)]
    return torch.cat(out)


def error_maps(images: torch.Tensor, reconstructions: torch.Tensor, sigma: float) -> torch.Tensor:
    """Anomaly maps (N, H, W): squared error per pixel, averaged over the 3 colour channels,
    then smoothed with a Gaussian blur.

    Why smoothing: the raw error is noisy, single pixels light up on sharp edges of good images.
    A defect covers a group of neighbouring pixels, so averaging each pixel with its neighbours
    keeps defects bright and fades isolated noise. sigma (in pixels) sets how wide the average is.
    """
    x = images.float() / 255.0 if images.dtype == torch.uint8 else images
    error = ((x - reconstructions) ** 2).mean(dim=1, keepdim=True)  # (N, 1, H, W)
    if sigma > 0:
        kernel = 2 * math.ceil(3 * sigma) + 1  # odd, covers +-3 sigma
        error = gaussian_blur(error, kernel_size=[kernel, kernel], sigma=[sigma, sigma])
    return error[:, 0]


@torch.no_grad()
def anomaly_maps(model: nn.Module, images: torch.Tensor, device: torch.device, sigma: float,
                 batch_size: int = 32) -> torch.Tensor:
    """Anomaly maps (N, H, W) on the CPU for uint8 images: rebuild, squared error and blur.

    Everything is computed on the device in batches. Why: the blur is a convolution with a
    25 x 25 kernel at sigma 4, about 20 times faster on the Apple GPU than on the CPU (measured
    on bottle: 1.3 s vs 30 s for 83 images), with the same result.
    """
    model.eval()
    maps = []
    for start in range(0, len(images), batch_size):
        x = to_float(images[start:start + batch_size], device)
        maps.append(error_maps(x, model(x), sigma).cpu())
    return torch.cat(maps)


def image_scores(maps: torch.Tensor) -> torch.Tensor:
    """One score per image: the highest value of its anomaly map. One clear defect anywhere
    is enough to make a product defective, so the maximum fits better than the mean."""
    return maps.flatten(1).amax(dim=1)


@torch.no_grad()
def time_per_image(model: nn.Module, images: torch.Tensor, device: torch.device,
                   sigma: float, warmup: int = 3) -> float:
    """Average seconds to score one image (batch of 1: rebuild + anomaly map + score), as in
    a factory where products arrive one at a time. The first calls are slower (the GPU
    prepares its programs), so a few warm-up images are not timed."""
    model.eval()

    def score_one(image: torch.Tensor) -> None:
        x = to_float(image[None], device)
        image_scores(error_maps(x, model(x), sigma))

    for image in images[:warmup]:
        score_one(image)
    synchronize(device)
    start = time.perf_counter()
    for image in images:
        score_one(image)
    synchronize(device)
    return (time.perf_counter() - start) / len(images)


def save_checkpoint(path: Path, model: nn.Module, settings: dict, history: list[dict],
                    run_id: str | None = None) -> None:
    """Save the weights together with what is needed to trust and reuse them later: the settings
    they were trained with, the loss per epoch and the MLflow run that recorded the training."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # CPU copies, so a file saved on the Apple GPU also loads on a machine without one (CI).
    weights = {name: tensor.cpu() for name, tensor in model.state_dict().items()}
    torch.save({"state_dict": weights, "settings": settings, "history": history,
                "run_id": run_id}, path)


def load_checkpoint(path: Path, settings: dict) -> dict | None:
    """The checkpoint saved at path, but only if it was trained with exactly these settings.

    Returns None when the file is missing, has an older format, or any setting differs (other
    hyperparameters, image size, seed, or a different list of training images). The caller then
    trains again, so a changed setting can never silently reuse old weights.
    """
    path = Path(path)
    if not path.exists():
        return None
    checkpoint = torch.load(path, weights_only=True)  # weights_only: plain data, no code
    if not isinstance(checkpoint, dict) or checkpoint.get("settings") != settings:
        return None
    return checkpoint

