"""PatchCore pieces on tiny hand-made tensors (CPU, no pretrained weights)."""

import torch

from inspection.patchcore import anomaly_maps, combine_layers, nearest_neighbours, to_patches

CPU = torch.device("cpu")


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
