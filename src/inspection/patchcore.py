"""PatchCore-style anomaly detection (Stage 3a), written by hand.

Method from Roth et al., "Towards Total Recall in Industrial Anomaly Detection" (CVPR 2022).
Why it works: a pretrained CNN describes every small area (patch) of an image with a list of
numbers (a feature vector). We store the patch vectors of the good training images in a
"memory bank". A test patch that is close to some stored patch looks like a place that good
products have; a patch far from all of them looks like nothing seen before. Its distance to the
nearest stored patch is its anomaly score. Nothing is trained: the memory bank is the model.
"""

import math
import time
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.transforms.functional import gaussian_blur

from inspection.device import synchronize
from inspection.features import stage_outputs, to_imagenet_input


def combine_layers(maps: list[torch.Tensor], neighbourhood: int) -> torch.Tensor:
    """One feature vector per position of the finest map: (N, C1 + C2 + ..., h, w).

    maps: feature maps (N, C, h, w) of several stages, finest first (e.g. layer2, layer3).
    1. Each map is averaged over a neighbourhood x neighbourhood window around every position.
       Why: the vector then describes a slightly larger area, and a good image that is shifted
       by a few pixels still matches the stored patches. At the border only the positions that
       exist are averaged (count_include_pad=False), so border vectors are not pulled to zero.
    2. Coarser maps are enlarged to the finest grid (bilinear interpolation), so every position
       has one vector from each stage: local detail (layer2) plus wider context (layer3).
    3. The vectors are joined along the channel dimension.
    """
    height, width = maps[0].shape[-2:]
    parts = []
    for m in maps:
        if neighbourhood > 1:
            m = F.avg_pool2d(m, kernel_size=neighbourhood, stride=1, padding=neighbourhood // 2,
                             count_include_pad=False)
        if m.shape[-2:] != (height, width):
            m = F.interpolate(m, size=(height, width), mode="bilinear", align_corners=False)
        parts.append(m)
    return torch.cat(parts, dim=1)


@torch.no_grad()
def patch_features(model: nn.Module, images: torch.Tensor, layers: list[str], neighbourhood: int,
                   device: torch.device, batch_size: int = 32) -> torch.Tensor:
    """Patch features (N, D, h, w) on the CPU for uint8 images, computed on the device in batches."""
    out = []
    for start in range(0, len(images), batch_size):
        x = to_imagenet_input(images[start:start + batch_size], device)
        maps = stage_outputs(model, x, layers)
        out.append(combine_layers([maps[layer] for layer in layers], neighbourhood).cpu())
    return torch.cat(out)


def to_patches(features: torch.Tensor) -> torch.Tensor:
    """(N, D, h, w) -> (N * h * w, D): one row per patch, in the order image, row, column.

    So row k is image k // (h * w), grid row (k % (h * w)) // w, grid column k % w.
    """
    return features.permute(0, 2, 3, 1).reshape(-1, features.shape[1])


@torch.no_grad()
def nearest_neighbours(queries: torch.Tensor, bank: torch.Tensor, device: torch.device,
                       batch_size: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    """For each query row: the Euclidean distance to its nearest bank row, and that row's index.

    Brute force: every query is compared with every bank row, on the device, a batch of queries
    at a time (one batch needs batch_size x len(bank) numbers of memory). Keep the bank on the
    device between calls: moving it costs time on every call.
    Why the matrix trick: |q - b|^2 = |q|^2 - 2 q.b + |b|^2, so all distances of a batch come
    from one matrix multiplication, which a GPU does very fast. |q|^2 is the same for every bank
    row, so it does not change which row is nearest and is left out. The formula subtracts
    large numbers, so tiny distances get rounding errors; it is used only to find the nearest
    row, and the distance to that row is then computed directly, which is exact.
    """
    bank = bank.to(device)
    bank_sq = (bank ** 2).sum(dim=1)
    distances, indices = [], []
    for start in range(0, len(queries), batch_size):
        q = queries[start:start + batch_size].to(device)
        # |b|^2 - 2 q.b for every pair, (batch, bank), in one fused multiply-add
        index = torch.addmm(bank_sq[None], q, bank.T, alpha=-2).argmin(dim=1)
        distances.append((q - bank[index]).norm(dim=1).cpu())
        indices.append(index.cpu())
    return torch.cat(distances), torch.cat(indices)


def seconds_per_image(score_one: Callable[[torch.Tensor], torch.Tensor], images: torch.Tensor,
                      device: torch.device, warmup: int = 3) -> float:
    """Average seconds for score_one(image) over the images, one image at a time, as in a
    factory where products arrive one by one. The first calls are slower (the GPU prepares
    its programs), so a few warm-up images are not timed."""
    with torch.no_grad():
        for image in images[:warmup]:
            score_one(image)
        synchronize(device)
        start = time.perf_counter()
        for image in images:
            score_one(image)
        synchronize(device)
    return (time.perf_counter() - start) / len(images)


@torch.no_grad()
def anomaly_maps(patch_scores: torch.Tensor, size: int, sigma: float,
                 device: torch.device) -> torch.Tensor:
    """Patch scores (N, h, w) -> anomaly maps (N, size, size) on the CPU.

    The coarse grid (32 x 32 for 256 px images) is enlarged to the image size by bilinear
    interpolation, then blurred with a Gaussian of sigma pixels, as in Stage 2: a defect covers
    neighbouring patches, isolated high patches are more often noise.
    """
    x = F.interpolate(patch_scores[:, None].to(device), size=(size, size), mode="bilinear",
                      align_corners=False)
    if sigma > 0:
        kernel = 2 * math.ceil(3 * sigma) + 1  # odd, covers +-3 sigma
        x = gaussian_blur(x, kernel_size=[kernel, kernel], sigma=[sigma, sigma])
    return x[:, 0].cpu()
