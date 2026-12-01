"""Grad-CAM on a hand-built tiny network and on an untrained ResNet-18 (CPU, nothing downloaded)."""

import pytest
import torch
from torch import nn

from inspection.classifier import build_classifier
from inspection.features import to_imagenet_input
from inspection.gradcam import cam_from_gradients, grad_cam

CPU = torch.device("cpu")


class TinyNet(nn.Module):
    """The end of a ResNet in miniature: one feature map, global average pooling, one output.
    Each feature is the mean of a 3 x 3 patch over the 3 colour channels (after ReLU), so it is
    positive only where the photo is bright."""

    def __init__(self, head_weight: float = 1.0, bias: float = 0.5) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 1, 3, padding=1), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(1, 1)
        with torch.no_grad():
            self.features[0].weight.fill_(1 / 27)
            self.features[0].bias.zero_()
            self.fc.weight.fill_(head_weight)
            self.fc.bias.fill_(bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.pool(self.features(x)).flatten(1))


def _bright_patch(size: int = 16) -> torch.Tensor:
    """A black uint8 image (1, 3, size, size) with a white 4 x 4 square in the top-left corner."""
    image = torch.zeros(1, 3, size, size, dtype=torch.uint8)
    image[:, :, 1:5, 1:5] = 255
    return image


def _random_images(n: int, size: int = 16, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (n, 3, size, size), dtype=torch.uint8, generator=generator)


def test_cam_from_gradients_hand_example() -> None:
    """Channel 1: maps [[1, 2], [3, 4]], gradient 0.5 everywhere, so weight 0.5.
    Channel 2: maps all 1, gradient -1 everywhere, so weight -1.
    Sum: [[0.5 - 1, 1 - 1], [1.5 - 1, 2 - 1]] = [[-0.5, 0], [0.5, 1]]; ReLU: [[0, 0], [0.5, 1]]."""
    activations = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]], [[1.0, 1.0], [1.0, 1.0]]]])
    gradients = torch.stack([torch.full((2, 2), 0.5), torch.full((2, 2), -1.0)])[None]
    expected = torch.tensor([[[0.0, 0.0], [0.5, 1.0]]])
    assert torch.allclose(cam_from_gradients(activations, gradients), expected)


def test_cam_from_gradients_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError, match="same shape"):
        cam_from_gradients(torch.zeros(1, 2, 3, 3), torch.zeros(1, 2, 3, 4))


def test_map_adds_up_to_logit_minus_bias() -> None:
    """With pooling and one linear layer after the mapped layer, every position gets its share of
    (logit - bias); all shares are positive here (ReLU features, positive weight), so none is cut."""
    model, images = TinyNet(), _random_images(2)
    maps, logits = grad_cam(model, images, CPU, layer="features", upsample=False)
    assert maps.shape == (2, 16, 16)
    with torch.no_grad():
        expected_logits = model(to_imagenet_input(images, CPU)).squeeze(1)
    assert torch.allclose(logits, expected_logits)
    assert torch.allclose(maps.sum(dim=(1, 2)), logits - 0.5, atol=1e-5)


def test_map_peaks_at_the_bright_patch() -> None:
    maps, _ = grad_cam(TinyNet(), _bright_patch(), CPU, layer="features")
    assert maps.shape == (1, 16, 16) and (maps >= 0).all()
    row, col = divmod(int(maps[0].argmax()), 16)
    assert row < 6 and col < 6  # the peak lies on or next to the white square
    assert maps[0, 10:, 10:].max() == 0  # the black part pushes nothing up


def test_negative_evidence_is_cut_to_zero() -> None:
    """With a negative head weight, the bright patch pushes the logit *down* (towards good):
    Grad-CAM shows only what pushes towards "defect", so the map is empty."""
    maps, _ = grad_cam(TinyNet(head_weight=-1.0), _bright_patch(), CPU, layer="features")
    assert maps.abs().max() == 0


def test_images_in_one_batch_do_not_mix() -> None:
    model, images = TinyNet(), _random_images(3)
    together, _ = grad_cam(model, images, CPU, layer="features", batch_size=3)
    one_by_one, _ = grad_cam(model, images, CPU, layer="features", batch_size=1)
    assert torch.allclose(together, one_by_one, atol=1e-6)


def test_frozen_model_still_works_and_stays_unchanged() -> None:
    """Every weight frozen (like the frozen classifier's backbone): the map still exists, the
    weights do not change and get no .grad."""
    model = TinyNet()
    for parameter in model.parameters():
        parameter.requires_grad = False
    before = {name: p.clone() for name, p in model.state_dict().items()}
    maps, logits = grad_cam(model, _random_images(2), CPU, layer="features", upsample=False)
    assert torch.allclose(maps.sum(dim=(1, 2)), logits - 0.5, atol=1e-5)
    assert all(torch.equal(before[name], p) for name, p in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())


def test_resnet_layer4_map_is_each_positions_share_of_the_logit() -> None:
    """On the real architecture (random weights): Grad-CAM of layer4 equals the hand formula
    ReLU(sum_k w_k * A_k / positions), with w the last layer's weights."""
    model = build_classifier("resnet18", None, CPU, train_layers=["layer4"], seed=0)
    images = _random_images(2, size=64)
    maps, _ = grad_cam(model, images, CPU, layer="layer4", upsample=False)
    with torch.no_grad():
        x = to_imagenet_input(images, CPU)
        for name in ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4"):
            x = getattr(model, name)(x)
        positions = x.shape[2] * x.shape[3]
        expected = torch.relu(torch.einsum("k,nkhw->nhw", model.fc.weight[0], x) / positions)
    assert maps.shape == (2, 2, 2)  # 64 px / 32 = 2 positions per side
    assert torch.allclose(maps, expected, atol=1e-5)
    full, _ = grad_cam(model, images, CPU, layer="layer4")
    assert full.shape == (2, 64, 64)


def test_unknown_layer() -> None:
    with pytest.raises(ValueError, match="unknown layer"):
        grad_cam(TinyNet(), _random_images(1), CPU, layer="layer9")
