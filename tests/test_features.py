"""Pretrained backbones: shapes and scaling, with random weights (tests never download)."""

import pytest
import torch

from inspection.features import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    feature_maps,
    load_backbone,
    stage_outputs,
    to_imagenet_input,
)

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def resnet18() -> torch.nn.Module:
    torch.manual_seed(0)
    return load_backbone("resnet18", weights_dir=None, device=CPU)


def test_backbone_is_in_evaluation_mode(resnet18: torch.nn.Module) -> None:
    assert not resnet18.training


def test_unknown_backbone_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown backbone"):
        load_backbone("vgg16", weights_dir=None, device=CPU)


def test_imagenet_scaling_maps_the_mean_colour_to_zero() -> None:
    """A pixel with exactly ImageNet's mean colour becomes 0 in every channel."""
    image = torch.tensor([round(m * 255) for m in IMAGENET_MEAN], dtype=torch.uint8)
    x = to_imagenet_input(image.view(1, 3, 1, 1).expand(1, 3, 2, 2), CPU)
    assert x.abs().max() < 0.5 / 255 / min(IMAGENET_STD)  # only the rounding to whole numbers


def test_each_stage_halves_the_size(resnet18: torch.nn.Module) -> None:
    """64 x 64 input: 4x smaller after the stem, then halved by each stage after layer1."""
    images = torch.zeros(2, 3, 64, 64, dtype=torch.uint8)
    maps = feature_maps(resnet18, images, ["layer1", "layer2", "layer3", "layer4"], CPU)
    assert {k: tuple(v.shape) for k, v in maps.items()} == {
        "layer1": (2, 64, 16, 16), "layer2": (2, 128, 8, 8),
        "layer3": (2, 256, 4, 4), "layer4": (2, 512, 2, 2)}


def test_only_requested_stages_are_returned_in_batches(resnet18: torch.nn.Module) -> None:
    images = torch.randint(0, 256, (5, 3, 32, 32), dtype=torch.uint8,
                           generator=torch.Generator().manual_seed(0))
    maps = feature_maps(resnet18, images, ["layer2"], CPU, batch_size=2)
    assert list(maps) == ["layer2"]
    with torch.no_grad():
        expected = stage_outputs(resnet18, to_imagenet_input(images, CPU), ["layer2"])["layer2"]
    torch.testing.assert_close(maps["layer2"], expected)


def test_unknown_layer_is_rejected(resnet18: torch.nn.Module) -> None:
    with pytest.raises(ValueError, match="unknown layers"):
        stage_outputs(resnet18, torch.zeros(1, 3, 32, 32), ["layer5"])


def test_random_test_weights_are_always_the_same_and_leave_the_random_state_alone() -> None:
    """Stage 5 tests save a model built on random weights and load it again: the weights must
    repeat. Drawing them must not change what other code draws next."""
    torch.manual_seed(1)
    expected_next = torch.rand(3)
    torch.manual_seed(1)
    first = load_backbone("resnet18", weights_dir=None, device=CPU)
    assert torch.equal(torch.rand(3), expected_next)
    second = load_backbone("resnet18", weights_dir=None, device=CPU)
    assert all(torch.equal(a, b) for a, b in zip(first.state_dict().values(), second.state_dict().values()))
