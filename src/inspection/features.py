"""Pretrained CNN backbones as fixed feature extractors (Stage 3).

Why: a network trained on ImageNet (1.2 million photos, 1,000 classes) has already learned
general visual building blocks: edges and colours in its first layers, textures and parts in the
middle. We reuse those layers without training them (transfer learning) to describe every small
area of a product photo; PatchCore (Stage 3a) then compares those descriptions with the ones of
good images.
"""

from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, Wide_ResNet50_2_Weights, get_model

# The ImageNet weights each backbone name uses (V1: the weights the PatchCore paper used).
BACKBONE_WEIGHTS = {
    "resnet18": ResNet18_Weights.IMAGENET1K_V1,
    "wide_resnet50_2": Wide_ResNet50_2_Weights.IMAGENET1K_V1,
}

# The four stages of a torchvision ResNet, from fine (layer1) to coarse (layer4).
STAGES = ("layer1", "layer2", "layer3", "layer4")

# Mean and standard deviation of ImageNet's pixels per colour channel (R, G, B). The networks
# learned from images scaled with these, so ours must be scaled the same way.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_backbone(name: str, weights_dir: Path | None, device: torch.device) -> nn.Module:
    """A torchvision ResNet in evaluation mode, with ImageNet weights from weights_dir.

    The weights file is downloaded into weights_dir on first use (torchvision's official URL);
    its checksum (part of the file name) is verified, so a damaged download fails loudly.
    weights_dir=None gives random weights: only for tests, which must not download anything.
    They are always the same random weights (seed 0, drawn without touching the global random
    state), so a test can save a model built on them and load it again later.

    Why eval(): batch norm then uses the averages stored during ImageNet training instead of the
    statistics of the current batch, so an image's features do not depend on the other images
    in its batch.
    """
    if name not in BACKBONE_WEIGHTS:
        raise ValueError(f"unknown backbone {name!r}; choose from {sorted(BACKBONE_WEIGHTS)}")
    if weights_dir is None:
        with torch.random.fork_rng(devices=[]):  # the global CPU random state is restored afterwards
            torch.manual_seed(0)
            return get_model(name, weights=None).to(device).eval()
    model = get_model(name, weights=None)
    if weights_dir is not None:
        state = torch.hub.load_state_dict_from_url(
            BACKBONE_WEIGHTS[name].url, model_dir=str(weights_dir), progress=False, check_hash=True)
        model.load_state_dict(state)
    return model.to(device).eval()


def to_imagenet_input(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    """uint8 images (N, 3, H, W) in 0..255 -> float32 on the device, scaled like ImageNet input:
    (pixel / 255 - mean) / std per colour channel."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (images.to(device).float() / 255.0 - mean) / std


def stage_outputs(model: nn.Module, x: torch.Tensor, layers: tuple[str, ...] | list[str]
                  ) -> dict[str, torch.Tensor]:
    """Feature maps of the requested ResNet stages for a batch x that is already scaled.

    Written out step by step (instead of a library helper) to show what a ResNet does: a 7 x 7
    convolution and a max pooling shrink the image 4 times, then the four stages follow, each
    halving height and width. The loop stops after the deepest requested stage, so unused
    stages cost nothing.
    """
    unknown = set(layers) - set(STAGES)
    if unknown:
        raise ValueError(f"unknown layers {sorted(unknown)}; choose from {STAGES}")
    x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    outputs = {}
    deepest = max(STAGES.index(layer) for layer in layers)
    for stage in STAGES[: deepest + 1]:
        x = getattr(model, stage)(x)
        if stage in layers:
            outputs[stage] = x
    return outputs


@torch.no_grad()
def feature_maps(model: nn.Module, images: torch.Tensor, layers: tuple[str, ...] | list[str],
                 device: torch.device, batch_size: int = 32) -> dict[str, torch.Tensor]:
    """Feature maps (N, C, h, w) on the CPU of the requested stages, for uint8 images, in batches."""
    parts: dict[str, list[torch.Tensor]] = {layer: [] for layer in layers}
    for start in range(0, len(images), batch_size):
        x = to_imagenet_input(images[start:start + batch_size], device)
        for layer, maps in stage_outputs(model, x, layers).items():
            parts[layer].append(maps.cpu())
    return {layer: torch.cat(maps) for layer, maps in parts.items()}
