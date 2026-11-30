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
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.transforms.functional import gaussian_blur

from inspection.device import synchronize
from inspection.features import stage_outputs, to_imagenet_input


def combine_layers(maps: list[torch.Tensor], neighbourhood: int, zero_border: bool = False) -> torch.Tensor:
    """One feature vector per position of the finest map: (N, C1 + C2 + ..., h, w).

    maps: feature maps (N, C, h, w) of several stages, finest first (e.g. layer2, layer3).
    1. Each map is averaged over a neighbourhood x neighbourhood window around every position.
       Why: the vector then describes a slightly larger area, and a good image that is shifted
       by a few pixels still matches the stored patches. At the border only the positions that
       exist are averaged (count_include_pad=False), so border vectors are not pulled to zero.
       zero_border=True instead divides by the full window, counting missing positions as zeros
       (as the anomalib library does): border vectors become smaller, and so do their distances,
       which damps the edge effect on textures (notebooks/03, section 7).
    2. Coarser maps are enlarged to the finest grid (bilinear interpolation), so every position
       has one vector from each stage: local detail (layer2) plus wider context (layer3).
    3. The vectors are joined along the channel dimension.
    """
    height, width = maps[0].shape[-2:]
    parts = []
    for m in maps:
        if neighbourhood > 1:
            m = F.avg_pool2d(m, kernel_size=neighbourhood, stride=1, padding=neighbourhood // 2,
                             count_include_pad=zero_border)
        if m.shape[-2:] != (height, width):
            m = F.interpolate(m, size=(height, width), mode="bilinear", align_corners=False)
        parts.append(m)
    return torch.cat(parts, dim=1)


@torch.no_grad()
def patch_features(model: nn.Module, images: torch.Tensor, layers: list[str], neighbourhood: int,
                   device: torch.device, batch_size: int = 32, pad: int = 0,
                   zero_border: bool = False) -> torch.Tensor:
    """Patch features (N, D, h, w) on the CPU for uint8 images, computed on the device in batches.

    pad: if > 0, each image is first extended by `pad` pixels on every side by mirroring its own
    edge (reflection padding), and the feature grid is then cut back to the positions of the
    original image. Why: at the image edge, the network's convolutions fill missing neighbours
    with zeros, so edge patches look unlike any place inside a product. With mirrored content
    around the image, the zeros are `pad` pixels farther out. The grid (h, w) and the meaning of
    each position stay the same as with pad=0, so maps and masks still line up.
    zero_border: how the neighbourhood average treats the image border (see combine_layers).
    """
    out = []
    for start in range(0, len(images), batch_size):
        x = to_imagenet_input(images[start:start + batch_size], device)
        if pad > 0:
            x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        maps = stage_outputs(model, x, layers)
        features = combine_layers([maps[layer] for layer in layers], neighbourhood, zero_border)
        if pad > 0:
            # Every layer's grid must start exactly at the original image's corner: pad has to be
            # a whole number of steps of the coarsest layer (e.g. 32 px = 2 steps of 16 px).
            coarsest_step = x.shape[-1] // maps[layers[-1]].shape[-1]
            if pad % coarsest_step != 0:
                raise ValueError(f"pad={pad} must be a multiple of {coarsest_step} px for layers {layers}")
            crop = pad // (x.shape[-1] // features.shape[-1])  # pad in grid positions of the finest layer
            features = features[..., crop:features.shape[-2] - crop, crop:features.shape[-1] - crop]
        out.append(features.cpu())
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
def greedy_coreset(patches: torch.Tensor, size: int, device: torch.device,
                   projection_dim: int | None = None, seed: int = 0) -> torch.Tensor:
    """Indices of `size` rows of patches, chosen so that every row has a close chosen row.

    Greedy farthest-point selection: start with one random row, then repeatedly add the row
    that is farthest from all rows chosen so far. Why not a random sample: most patches are
    common (background, plain surfaces), so a random 10% keeps many near-copies of those and
    may drop rare but normal patches, which would then look unusual at test time. The greedy
    choice spreads the chosen rows over everything that occurs, rare patches included.

    projection_dim: if set, distances are measured after multiplying the rows by a fixed random
    matrix down to this many numbers. Random projections keep distances roughly the same
    (Johnson-Lindenstrauss), and the selection gets much cheaper. Only the choice uses the
    projection; the caller keeps the chosen rows with all their numbers.
    """
    generator = torch.Generator().manual_seed(seed)
    x = patches.to(device)
    if projection_dim is not None and projection_dim < x.shape[1]:
        projection = torch.randn(x.shape[1], projection_dim, generator=generator)
        x = x @ (projection / math.sqrt(projection_dim)).to(device)
    first = int(torch.randint(len(x), (1,), generator=generator))
    chosen = torch.empty(size, dtype=torch.long, device=device)
    chosen[0] = first
    # Squared distance of every row to its nearest chosen row, updated after each choice.
    # |x - c|^2 = |x|^2 - 2 x.c + |c|^2: one matrix-vector product per step, 6 times faster on the
    # Apple GPU than subtracting c from every row (measured: 1.2 vs 7 ms per step, same choices).
    x_sq = (x ** 2).sum(dim=1)
    nearest = x_sq - 2 * (x @ x[first]) + x_sq[first]
    for i in range(1, size):
        farthest = nearest.argmax()  # stays on the device: no waiting for the GPU in the loop
        chosen[i] = farthest
        nearest = torch.minimum(nearest, x_sq - 2 * (x @ x[farthest]) + x_sq[farthest])
    return chosen.cpu()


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


@dataclass
class PatchCore:
    """The steps of notebooks/03 sections 2 and 3 in one object: a pretrained backbone, the
    fixed settings and, after fit(), the memory bank (a greedy coreset of the good patches).

    Why a class: the backbone, the settings and the bank always belong together; scoring with
    the bank of another backbone or other layers would give meaningless distances.
    """
    backbone: nn.Module
    layers: list[str]
    neighbourhood: int
    sigma: float
    image_size: int
    device: torch.device
    memory_bank: torch.Tensor | None = None  # (patches, numbers per patch), on the device
    pad: int = 0  # mirror padding in pixels (see patch_features); the bank must use the same value
    zero_border: bool = False  # border averaging (see combine_layers); the bank must use the same value

    def fit(self, images: torch.Tensor, coreset_fraction: float, projection_dim: int | None,
            seed: int, selection: str = "greedy") -> dict:
        """Build the memory bank from good images; returns sizes and times (seconds).

        selection: "greedy" keeps the greedy coreset (the method as fixed in config.yaml);
        "random" keeps a random sample of the same size instead, only to compare the two in the
        ablation of notebooks/03 (the same random draw as in its section 3).
        """
        if selection not in ("greedy", "random"):
            raise ValueError(f"selection must be 'greedy' or 'random', not {selection!r}")
        start = time.perf_counter()
        patches = to_patches(patch_features(self.backbone, images, self.layers, self.neighbourhood,
                                            self.device, pad=self.pad, zero_border=self.zero_border)
                             ).to(self.device)
        synchronize(self.device)
        feature_seconds = time.perf_counter() - start
        size = max(1, int(len(patches) * coreset_fraction))
        start = time.perf_counter()
        if selection == "greedy":
            chosen = greedy_coreset(patches, size, self.device, projection_dim, seed)
        else:
            chosen = torch.randperm(len(patches), generator=torch.Generator().manual_seed(seed))[:size]
        synchronize(self.device)
        self.memory_bank = patches[chosen.to(self.device)]
        return {"all_patches": len(patches), "bank_patches": size, "feature_seconds": feature_seconds,
                "coreset_seconds": time.perf_counter() - start}

    @torch.no_grad()
    def patch_distances(self, images: torch.Tensor, batch_size: int = 32
                        ) -> tuple[torch.Tensor, torch.Tensor]:
        """Distance of every patch to its nearest memory-bank patch, and that patch's row in the
        bank, as grids (images, h, w) on the CPU. In batches, to keep memory small."""
        if self.memory_bank is None:
            raise RuntimeError("call fit() or set memory_bank first")
        distances, indices = [], []
        for start in range(0, len(images), batch_size):
            features = patch_features(self.backbone, images[start:start + batch_size], self.layers,
                                      self.neighbourhood, self.device, pad=self.pad,
                                      zero_border=self.zero_border)
            n, _, h, w = features.shape
            d, i = nearest_neighbours(to_patches(features), self.memory_bank, self.device)
            distances.append(d.view(n, h, w))
            indices.append(i.view(n, h, w))
        return torch.cat(distances), torch.cat(indices)

    def predict(self, images: torch.Tensor, batch_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
        """Anomaly maps (N, image_size, image_size) and image scores (N,) for uint8 images.
        Image score = highest value of the map, as in Stage 2 and MVTec's official script."""
        distances, _ = self.patch_distances(images, batch_size)
        maps = anomaly_maps(distances, self.image_size, self.sigma, self.device)
        return maps, maps.flatten(1).amax(dim=1)


def save_memory_bank(path: Path, memory_bank: torch.Tensor, settings: dict, info: dict) -> None:
    """Save a memory bank with the settings and images it was built from (CPU copy, so it also
    loads on a machine without a GPU)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"memory_bank": memory_bank.cpu(), "settings": settings, "info": info}, path)


def load_memory_bank(path: Path, settings: dict) -> dict | None:
    """The saved memory bank, but only if it was built with exactly these settings (backbone,
    layers, coreset, seed, image size, list of training images); otherwise None, and the caller
    builds it again. As for the Stage 2 checkpoints: a changed setting never reuses an old bank."""
    path = Path(path)
    if not path.exists():
        return None
    saved = torch.load(path, weights_only=True)  # weights_only: plain data, no code
    if not isinstance(saved, dict) or saved.get("settings") != settings:
        return None
    return saved
