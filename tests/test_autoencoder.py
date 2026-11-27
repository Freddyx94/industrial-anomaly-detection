"""Autoencoder: shapes, anomaly maps and the training loop, on tiny CPU examples."""

from pathlib import Path

import pytest
import torch

from inspection.autoencoder import (
    ConvAutoencoder,
    anomaly_maps,
    error_maps,
    image_scores,
    load_checkpoint,
    reconstruct,
    save_checkpoint,
    time_per_image,
    train_autoencoder,
)

CPU = torch.device("cpu")


def _tiny_images(n: int, size: int = 16, seed: int = 0) -> torch.Tensor:
    return torch.randint(0, 256, (n, 3, size, size), dtype=torch.uint8,
                         generator=torch.Generator().manual_seed(seed))


def test_output_has_input_shape_and_range() -> None:
    model = ConvAutoencoder().eval()
    x = torch.rand(2, 3, 64, 64)
    out = model(x)
    assert out.shape == x.shape
    assert out.min() >= 0 and out.max() <= 1  # sigmoid output, like the input pixels


def test_bottleneck_is_32_times_smaller_per_side() -> None:
    """5 halvings: 256 -> 8 pixels per side, latent_channels channels."""
    model = ConvAutoencoder(latent_channels=16)
    assert model.encoder(torch.zeros(1, 3, 256, 256)).shape == (1, 16, 8, 8)


def test_error_map_is_zero_for_a_perfect_rebuild() -> None:
    images = _tiny_images(2)
    maps = error_maps(images, images.float() / 255, sigma=2)
    assert maps.shape == (2, 16, 16)
    assert torch.count_nonzero(maps) == 0


def test_error_map_without_smoothing_is_mean_squared_error_over_channels() -> None:
    """One pixel wrong by 0.5 in one of 3 channels: (0.5 ** 2) / 3 there, 0 elsewhere."""
    images = torch.zeros(1, 3, 4, 4, dtype=torch.uint8)
    rebuilt = torch.zeros(1, 3, 4, 4)
    rebuilt[0, 1, 2, 3] = 0.5
    maps = error_maps(images, rebuilt, sigma=0)
    assert maps[0, 2, 3] == pytest.approx(0.25 / 3)
    assert maps.sum() == pytest.approx(0.25 / 3)


def test_smoothing_spreads_a_single_pixel_and_keeps_the_maximum_there() -> None:
    images = torch.zeros(1, 3, 21, 21, dtype=torch.uint8)
    rebuilt = torch.zeros(1, 3, 21, 21)
    rebuilt[0, :, 10, 10] = 1.0
    raw, smooth = error_maps(images, rebuilt, sigma=0), error_maps(images, rebuilt, sigma=2)
    assert smooth[0, 10, 10] < raw[0, 10, 10]  # the peak is spread out
    assert smooth[0, 10, 11] > 0  # ...onto the neighbours
    assert smooth[0].argmax() == 10 * 21 + 10  # still highest at the same place


def test_anomaly_maps_in_batches_equal_the_step_by_step_maps() -> None:
    """Rebuild + error map in batches of 2 gives the same maps as doing all 5 images at once."""
    torch.manual_seed(0)
    model = ConvAutoencoder(channels=(4, 8), latent_channels=2).eval()
    images = _tiny_images(5)
    expected = error_maps(images, reconstruct(model, images, CPU), sigma=1)
    maps = anomaly_maps(model, images, CPU, sigma=1, batch_size=2)
    assert maps.shape == (5, 16, 16)
    torch.testing.assert_close(maps, expected)


def test_image_score_is_the_map_maximum() -> None:
    maps = torch.tensor([[[0.1, 0.2], [0.3, 0.05]], [[0.0, 0.9], [0.1, 0.1]]])
    assert torch.equal(image_scores(maps), torch.tensor([0.3, 0.9]))


def test_training_lowers_the_loss_and_keeps_the_best_epoch() -> None:
    torch.manual_seed(0)
    model = ConvAutoencoder(channels=(4, 8), latent_channels=2)
    train, val = _tiny_images(8), _tiny_images(4, seed=1)
    model, history = train_autoencoder(model, train, val, CPU, epochs=15, patience=15,
                                       batch_size=4, learning_rate=1e-2, seed=0)
    assert len(history) == 15
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    best = min(row["val_loss"] for row in history)
    rebuilt = reconstruct(model, val, CPU)
    assert rebuilt.shape == val.shape
    # The returned model is the best epoch's: its validation loss equals the best one seen.
    assert ((val.float() / 255 - rebuilt) ** 2).mean().item() == pytest.approx(best, rel=1e-4)


def test_early_stopping_ends_after_patience_epochs_without_gain() -> None:
    """With a learning rate of 0 the weights never change, so the validation loss never
    improves after epoch 1: training stops after 1 + patience epochs. (A model without batch
    norm, because batch norm's running averages change even when the weights do not.)"""
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 3, kernel_size=1), torch.nn.Sigmoid())
    _, history = train_autoencoder(model, _tiny_images(4), _tiny_images(2, seed=1), CPU,
                                   epochs=50, patience=3, batch_size=4, learning_rate=0.0,
                                   seed=0)
    assert len(history) == 4


def test_time_per_image_is_positive() -> None:
    model = ConvAutoencoder(channels=(4, 8), latent_channels=2)
    assert time_per_image(model, _tiny_images(3), CPU, sigma=1, warmup=1) > 0


def test_checkpoint_round_trip_and_settings_check(tmp_path: Path) -> None:
    model = ConvAutoencoder(channels=(4, 8), latent_channels=2)
    settings = {"latent_channels": 2, "seed": 0, "train_images": ["a.png", "b.png"]}
    history = [{"epoch": 1, "train_loss": 0.5, "val_loss": 0.6, "seconds": 1.0}]
    path = tmp_path / "models" / "ae.pt"
    save_checkpoint(path, model, settings, history, run_id="abc")

    loaded = load_checkpoint(path, settings)
    assert loaded["history"] == history and loaded["run_id"] == "abc"
    copy = ConvAutoencoder(channels=(4, 8), latent_channels=2)
    copy.load_state_dict(loaded["state_dict"])
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(),
                                                 copy.state_dict().values()))

    assert load_checkpoint(path, {**settings, "seed": 1}) is None  # a setting changed
    assert load_checkpoint(path, {**settings, "train_images": ["a.png"]}) is None  # other images
    assert load_checkpoint(tmp_path / "missing.pt", settings) is None


def test_old_format_checkpoint_is_not_reused(tmp_path: Path) -> None:
    """A file with only the weights (no settings) cannot be trusted, so it is not loaded."""
    path = tmp_path / "ae.pt"
    torch.save(ConvAutoencoder(channels=(4, 8), latent_channels=2).state_dict(), path)
    assert load_checkpoint(path, {"seed": 0}) is None

