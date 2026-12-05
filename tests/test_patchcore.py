"""PatchCore pieces on tiny hand-made tensors (CPU, no pretrained weights)."""

import pytest
import torch
from torch import nn

from inspection.features import load_backbone
from inspection.patchcore import (PatchCore, anomaly_maps, combine_layers, greedy_coreset,
                                  load_memory_bank, nearest_neighbours, patch_features,
                                  save_memory_bank, to_patches)

CPU = torch.device("cpu")
# "Distance 0" up to rounding. On Linux, PyTorch's CPU library (oneDNN) rounds a batch of 3 images
# slightly differently from 1 image: features of the same image differ by about 4e-6 (measured
# 2026-12-05 in the Docker image), so a training image scores about 2e-5 instead of exactly 0.
# On a Mac both give the same bits. test_predict.py uses the same tolerance.
ZERO = pytest.approx(0.0, abs=1e-4)


def test_combine_layers_joins_channels_on_the_finest_grid() -> None:
    fine, coarse = torch.rand(2, 4, 8, 8), torch.rand(2, 6, 4, 4)
    assert combine_layers([fine, coarse], neighbourhood=3).shape == (2, 10, 8, 8)


def test_neighbourhood_of_one_keeps_the_finest_map_unchanged() -> None:
    fine, coarse = torch.rand(1, 3, 4, 4), torch.rand(1, 2, 2, 2)
    torch.testing.assert_close(combine_layers([fine, coarse], neighbourhood=1)[:, :3], fine)


def test_neighbourhood_average_by_hand() -> None:
    """3 x 3 average: the centre of a 3 x 3 map is the mean of all 9 values; a corner is the
    mean of its 4 existing neighbours (positions outside the map are not counted as zeros)."""
    m = torch.arange(9.0).view(1, 1, 3, 3)  # 0 1 2 / 3 4 5 / 6 7 8
    out = combine_layers([m], neighbourhood=3)[0, 0]
    assert out[1, 1] == 4.0  # (0 + 1 + ... + 8) / 9
    assert out[0, 0] == 2.0  # (0 + 1 + 3 + 4) / 4


def test_zero_border_counts_missing_neighbours_as_zeros() -> None:
    """The same 3 x 3 map with zero_border=True: the corner is now (0 + 1 + 3 + 4) / 9 = 8/9,
    the middle of the top row (0 + 1 + 2 + 3 + 4 + 5) / 9 = 15/9; the centre stays 4."""
    m = torch.arange(9.0).view(1, 1, 3, 3)
    out = combine_layers([m], neighbourhood=3, zero_border=True)[0, 0]
    torch.testing.assert_close(out[0, 0], torch.tensor(8 / 9))
    torch.testing.assert_close(out[0, 1], torch.tensor(15 / 9))
    assert out[1, 1] == 4.0


def test_zero_border_changes_only_the_outer_ring_of_one_layer() -> None:
    m = torch.rand(2, 5, 6, 6, generator=torch.Generator().manual_seed(7))
    plain, zeros = combine_layers([m], 3), combine_layers([m], 3, zero_border=True)
    torch.testing.assert_close(zeros[..., 1:-1, 1:-1], plain[..., 1:-1, 1:-1])
    assert (zeros[..., 0, :] < plain[..., 0, :]).all()  # fewer than 9 real neighbours, divided by 9


def test_to_patches_order_is_image_row_column() -> None:
    features = torch.zeros(2, 3, 4, 5)
    features[1, :, 2, 3] = torch.tensor([7.0, 8.0, 9.0])
    patches = to_patches(features)
    assert patches.shape == (2 * 4 * 5, 3)
    k = 1 * 4 * 5 + 2 * 5 + 3  # image 1, row 2, column 3
    assert patches[k].tolist() == [7.0, 8.0, 9.0]


def test_nearest_neighbour_by_hand() -> None:
    """Query (1, 2); bank (1, 3) at distance 1 and (4, 6) at distance 5 -> distance 1, index 0."""
    distance, index = nearest_neighbours(torch.tensor([[1.0, 2.0]]),
                                         torch.tensor([[1.0, 3.0], [4.0, 6.0]]), CPU)
    assert distance.tolist() == [1.0]
    assert index.tolist() == [0]


def test_nearest_neighbours_match_brute_force_in_batches() -> None:
    g = torch.Generator().manual_seed(0)
    queries, bank = torch.randn(50, 16, generator=g), torch.randn(30, 16, generator=g)
    distance, index = nearest_neighbours(queries, bank, CPU, batch_size=7)
    expected_distance, expected_index = torch.cdist(queries, bank).min(dim=1)
    torch.testing.assert_close(distance, expected_distance)
    assert torch.equal(index, expected_index)


def test_a_patch_stored_in_the_bank_has_distance_zero() -> None:
    """Large feature values (like real ones) must still give exactly 0, not a rounding error."""
    bank = 100 * torch.randn(20, 64, generator=torch.Generator().manual_seed(1))
    distance, index = nearest_neighbours(bank[[3, 11]], bank, CPU)
    assert distance.tolist() == [0.0, 0.0]
    assert index.tolist() == [3, 11]


def test_anomaly_map_size_and_constant_scores() -> None:
    """A constant patch grid gives a constant map of the image size (blur keeps a constant)."""
    maps = anomaly_maps(torch.full((2, 4, 4), 3.0), size=32, sigma=2, device=CPU)
    assert maps.shape == (2, 32, 32)
    torch.testing.assert_close(maps, torch.full((2, 32, 32), 3.0))


def test_greedy_coreset_by_hand() -> None:
    """Points 0, 1, 2 and 10; keep 2. Whatever the random start, greedy keeps the far point 10
    (or starts there and then takes 0), so every point is within 2 of a kept one. A random pair
    such as {0, 1} would leave 10 at distance 9."""
    points = torch.tensor([[0.0], [1.0], [2.0], [10.0]])
    for seed in range(10):
        chosen = greedy_coreset(points, 2, CPU, seed=seed)
        coverage, _ = nearest_neighbours(points, points[chosen], CPU)
        assert coverage.max() <= 2.0


def test_greedy_coreset_returns_distinct_rows_with_projection() -> None:
    patches = torch.randn(500, 64, generator=torch.Generator().manual_seed(2))
    chosen = greedy_coreset(patches, 50, CPU, projection_dim=8, seed=0)
    assert chosen.shape == (50,)
    assert len(set(chosen.tolist())) == 50


def test_greedy_coreset_keeps_a_small_far_group() -> None:
    """A dense group of 950 points and a small far group of 50: greedy keeps points of both."""
    g = torch.Generator().manual_seed(3)
    patches = torch.cat([torch.randn(950, 2, generator=g), 20 + torch.randn(50, 2, generator=g)])
    chosen = greedy_coreset(patches, 20, CPU, seed=0)
    assert (chosen >= 950).any() and (chosen < 950).any()
    coverage, _ = nearest_neighbours(patches, patches[chosen], CPU)
    assert coverage.max() < 3.0


class _BlockNet(nn.Module):
    """Stand-in for a ResNet (same attribute names) in which every output position sees only its
    own square of pixels: kernel = stride, no zero padding. layer2 then has one position per
    8 x 8 pixels and layer3 one per 16 x 16, as in a real ResNet, but nothing leaks across blocks."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.conv1 = nn.Conv2d(3, 4, kernel_size=2, stride=2)
        self.bn1, self.relu, self.maxpool = nn.Identity(), nn.ReLU(), nn.MaxPool2d(2)
        self.layer1 = nn.Identity()
        self.layer2 = nn.Conv2d(4, 5, kernel_size=2, stride=2)
        self.layer3 = nn.Conv2d(5, 6, kernel_size=2, stride=2)


def test_mirror_padding_keeps_every_position_in_its_place() -> None:
    """Pad 16 px and cut the grid back: in a network without zero padding, the layer2 numbers
    must be exactly the ones of the unpadded image at every position. If the cut were one
    position off, they would not match. layer3 is enlarged to the layer2 grid by interpolation,
    which at the outermost positions now also uses the mirrored content, so there only the inner
    positions must match."""
    images = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8, generator=torch.Generator().manual_seed(4))
    net = _BlockNet()
    plain = patch_features(net, images, ["layer2", "layer3"], neighbourhood=1, device=CPU)
    padded = patch_features(net, images, ["layer2", "layer3"], neighbourhood=1, device=CPU, pad=16)
    assert padded.shape == plain.shape == (2, 5 + 6, 8, 8)
    torch.testing.assert_close(padded[:, :5], plain[:, :5])  # layer2, all positions
    torch.testing.assert_close(padded[:, 5:, 1:-1, 1:-1], plain[:, 5:, 1:-1, 1:-1])  # layer3, inner positions
    assert not torch.allclose(padded[:, 5:, 0], plain[:, 5:, 0])  # the edge row now sees mirrored content


def test_mirror_padding_must_fit_the_coarsest_grid() -> None:
    """8 px is one layer2 step but half a layer3 step: the layer3 grid would no longer start at
    the image corner, so it is refused."""
    images = torch.zeros(1, 3, 64, 64, dtype=torch.uint8)
    with pytest.raises(ValueError, match="multiple of 16"):
        patch_features(_BlockNet(), images, ["layer2", "layer3"], neighbourhood=1, device=CPU, pad=8)


def _tiny_model() -> PatchCore:
    torch.manual_seed(0)
    backbone = load_backbone("resnet18", weights_dir=None, device=CPU)  # random weights, no download
    return PatchCore(backbone, ["layer2", "layer3"], neighbourhood=3, sigma=1, image_size=64, device=CPU)


@pytest.mark.parametrize(("pad", "zero_border"), [(0, False), (16, False), (0, True)])
def test_patchcore_scores_a_training_image_zero_with_the_full_bank(pad: int, zero_border: bool) -> None:
    """With coreset_fraction 1.0 every training patch is in the bank, so a training image gets
    distance 0 everywhere: map and score 0. A new image scores higher. With mirror padding the
    grid keeps the size of the original image (8 x 8 for 64 px)."""
    g = torch.Generator().manual_seed(0)
    train = torch.randint(0, 256, (3, 3, 64, 64), dtype=torch.uint8, generator=g)
    model = _tiny_model()
    model.pad, model.zero_border = pad, zero_border
    info = model.fit(train, coreset_fraction=1.0, projection_dim=None, seed=0)
    assert info["all_patches"] == info["bank_patches"] == 3 * 8 * 8  # 64 px -> 8 x 8 layer2 grid
    maps, scores = model.predict(train[:1])
    assert maps.shape == (1, 64, 64)
    assert scores.item() == ZERO
    _, new_score = model.predict(torch.randint(0, 256, (1, 3, 64, 64), dtype=torch.uint8, generator=g))
    assert new_score.item() > 0


@pytest.mark.parametrize(("layers", "grid"), [(["layer2"], 8), (["layer3"], 4)])
def test_patchcore_with_one_layer_uses_that_layers_grid(layers: list[str], grid: int) -> None:
    """The single-layer variants of the ablation: layer2 has one position per 8 x 8 pixels,
    layer3 one per 16 x 16 (8 x 8 and 4 x 4 for 64 px). The map is still enlarged to the image."""
    train = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8, generator=torch.Generator().manual_seed(6))
    model = _tiny_model()
    model.layers = layers
    info = model.fit(train, coreset_fraction=1.0, projection_dim=None, seed=0)
    assert info["all_patches"] == 2 * grid * grid
    maps, scores = model.predict(train[:1])
    assert maps.shape == (1, 64, 64)
    assert scores.item() == ZERO


def test_random_selection_keeps_training_patches_of_the_coreset_size() -> None:
    """selection="random": as many rows as the coreset would keep, each one a real training
    patch (distance 0 to the full set of patches), and the same rows for the same seed."""
    train = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8, generator=torch.Generator().manual_seed(5))
    model, again = _tiny_model(), _tiny_model()
    info = model.fit(train, coreset_fraction=0.25, projection_dim=None, seed=0, selection="random")
    again.fit(train, coreset_fraction=0.25, projection_dim=None, seed=0, selection="random")
    assert info["bank_patches"] == len(model.memory_bank) == int(2 * 8 * 8 * 0.25)
    torch.testing.assert_close(model.memory_bank, again.memory_bank)
    all_patches = to_patches(patch_features(model.backbone, train, model.layers, model.neighbourhood, CPU))
    distance, _ = nearest_neighbours(model.memory_bank, all_patches, CPU)
    assert distance.max().item() == 0.0


def test_unknown_selection_is_refused() -> None:
    with pytest.raises(ValueError, match="'greedy' or 'random'"):
        _tiny_model().fit(torch.zeros(1, 3, 64, 64, dtype=torch.uint8), 0.5, None, 0, selection="best")


def test_patchcore_batches_give_the_same_maps() -> None:
    g = torch.Generator().manual_seed(1)
    images = torch.randint(0, 256, (5, 3, 64, 64), dtype=torch.uint8, generator=g)
    model = _tiny_model()
    model.fit(images[:3], coreset_fraction=0.5, projection_dim=8, seed=0)
    torch.testing.assert_close(model.predict(images, batch_size=2)[0], model.predict(images, batch_size=5)[0])


def test_memory_bank_is_reused_only_with_the_same_settings(tmp_path) -> None:
    bank, settings = torch.rand(4, 3), {"backbone": "resnet18", "train_images": ["a.png", "b.png"]}
    save_memory_bank(tmp_path / "bank.pt", bank, settings, {"bank_patches": 4})
    saved = load_memory_bank(tmp_path / "bank.pt", settings)
    torch.testing.assert_close(saved["memory_bank"], bank)
    assert saved["info"] == {"bank_patches": 4}
    assert load_memory_bank(tmp_path / "bank.pt", {**settings, "train_images": ["a.png"]}) is None
    assert load_memory_bank(tmp_path / "missing.pt", settings) is None
