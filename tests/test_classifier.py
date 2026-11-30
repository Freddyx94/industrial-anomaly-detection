"""Classifier pieces (Stage 3b) on hand-made tables and tiny CPU images (no pretrained weights)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from inspection.classifier import (apply_trained_weights, augment, balanced_batches,
                                   build_classifier, image_ids, load_classifier, make_splits,
                                   pick_training_defects, predict_logits, save_classifier,
                                   train_classifier, trained_weights)
from inspection.metrics import image_auroc

CPU = torch.device("cpu")


def _index(category: str = "widget", types: dict[str, int] | None = None) -> pd.DataFrame:
    """A fake dataset index: 6 train good, 5 test good and test defects per type."""
    types = types or {"scratch": 4, "dent": 3, "crack": 5}
    rows = [("train", "good", 0, i) for i in range(6)] + [("test", "good", 0, i) for i in range(5)]
    rows += [("test", t, 1, i) for t, n in types.items() for i in range(n)]
    return pd.DataFrame([{"category": category, "split": s, "defect_type": t, "label": label,
                          "image_path": Path("data/mvtec_ad") / category / s / t / f"{i:03d}.png"}
                         for s, t, label, i in rows])


def _images(n: int, size: int = 32, seed: int = 0) -> torch.Tensor:
    return torch.randint(0, 256, (n, 3, size, size), dtype=torch.uint8,
                         generator=torch.Generator().manual_seed(seed))


# --- The split ------------------------------------------------------------------------------

def test_image_ids_are_category_split_type_file() -> None:
    assert image_ids(_index().iloc[[0, -1]]) == ["widget/train/good/000.png",
                                                 "widget/test/crack/004.png"]


def test_pick_takes_the_same_number_from_every_defect_type() -> None:
    index = _index()
    picked = pick_training_defects(index, defects_per_type=2, seed=0)
    assert index[picked].groupby("defect_type").size().to_dict() == {"crack": 2, "dent": 2, "scratch": 2}


def test_pick_takes_only_test_defects() -> None:
    index = _index()
    picked = index[pick_training_defects(index, defects_per_type=2, seed=0)]
    assert (picked["split"] == "test").all() and (picked["label"] == 1).all()


def test_pick_repeats_with_the_same_seed_and_changes_with_another() -> None:
    index = _index(types={"scratch": 20, "dent": 20})
    first = pick_training_defects(index, 2, seed=0)
    assert first.equals(pick_training_defects(index, 2, seed=0))
    assert not first.equals(pick_training_defects(index, 2, seed=1))


def test_pick_keeps_every_type_in_the_evaluation() -> None:
    with pytest.raises(ValueError, match="none for evaluation"):
        pick_training_defects(_index(types={"scratch": 4, "dent": 2}), defects_per_type=2, seed=0)


def test_pick_refuses_several_categories_at_once() -> None:
    with pytest.raises(ValueError, match="one category"):
        pick_training_defects(pd.concat([_index("a"), _index("b")]), 2, seed=0)


def test_make_splits_lists_every_test_image_once_per_split() -> None:
    index = pd.concat([_index("a"), _index("b", types={"hole": 3})], ignore_index=True)
    splits = make_splits(index, ["a", "b"], defects_per_type=1, seeds=[0, 1, 2])
    n_test = {"a": 5 + 12, "b": 5 + 3}
    for (category, seed), rows in splits.groupby(["category", "split"]):
        assert len(rows) == rows["image"].nunique() == n_test[category]
        train = rows[rows["part"] == "train"]
        assert len(train) == (3 if category == "a" else 1) and (train["label"] == 1).all()
        assert (rows.loc[rows["label"] == 0, "part"] == "eval").all()  # good test images: all eval
    assert set(splits["split"]) == {0, 1, 2}


# --- Augmentation and batches ---------------------------------------------------------------

def test_augment_flips_by_hand() -> None:
    image = torch.tensor([[1, 2], [3, 4]]).view(1, 1, 2, 2).repeat(64, 1, 1, 1)
    out = augment(image, ["hflip"], torch.Generator().manual_seed(0))
    plain, flipped = torch.tensor([[1, 2], [3, 4]]), torch.tensor([[2, 1], [4, 3]])
    is_plain = (out[:, 0] == plain).flatten(1).all(1)
    is_flipped = (out[:, 0] == flipped).flatten(1).all(1)
    assert (is_plain | is_flipped).all() and is_plain.any() and is_flipped.any()


def test_rot90_gives_all_four_turns_and_nothing_else() -> None:
    base = torch.tensor([[1, 2], [3, 4]])
    turns = [torch.rot90(base, k).flatten().tolist() for k in range(4)]
    out = augment(base.view(1, 1, 2, 2).repeat(64, 1, 1, 1), ["rot90"], torch.Generator().manual_seed(0))
    seen = {tuple(o.flatten().tolist()) for o in out}
    assert seen == {tuple(t) for t in turns}


def test_augment_only_moves_pixels() -> None:
    images = _images(8, size=16)
    out = augment(images, ["hflip", "vflip", "rot90"], torch.Generator().manual_seed(0))
    assert torch.equal(out.flatten(1).sort(dim=1).values, images.flatten(1).sort(dim=1).values)


def test_augment_with_no_operations_changes_nothing() -> None:
    images = _images(4)
    assert torch.equal(augment(images, [], torch.Generator().manual_seed(0)), images)


def test_augment_refuses_unknown_operations_and_rot90_of_non_square_images() -> None:
    with pytest.raises(ValueError, match="unknown augmentations"):
        augment(_images(2), ["colour_jitter"], torch.Generator())
    with pytest.raises(ValueError, match="square"):
        augment(torch.zeros(2, 3, 8, 16), ["rot90"], torch.Generator())


def test_balanced_batches_show_every_good_image_once_with_as_many_defects() -> None:
    batches = balanced_batches(n_good=21, n_defect=3, batch_size=8, generator=torch.Generator().manual_seed(0))
    assert len(batches) == 6  # 21 good images, 4 per batch: 5 full batches and one of 1
    good = torch.cat([g for g, _ in batches])
    assert sorted(good.tolist()) == list(range(21))
    assert all(len(g) == len(d) for g, d in batches)
    assert all(0 <= i < 3 for _, d in batches for i in d.tolist())


def test_balanced_batches_need_an_even_batch_size() -> None:
    with pytest.raises(ValueError, match="even"):
        balanced_batches(10, 2, batch_size=7, generator=torch.Generator())


# --- The model and training -----------------------------------------------------------------

def test_build_classifier_has_one_output_and_freezes_all_but_the_new_layer() -> None:
    model = build_classifier("resnet18", None, CPU, train_layers=[], seed=0)
    assert model(torch.rand(2, 3, 32, 32)).shape == (2, 1)
    assert {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad} == {"fc"}


def test_build_classifier_can_also_train_layer4() -> None:
    model = build_classifier("resnet18", None, CPU, train_layers=["layer4"], seed=0)
    assert {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad} == {"fc", "layer4"}


def test_build_classifier_starts_the_new_layer_from_the_same_weights() -> None:
    a = build_classifier("resnet18", None, CPU, [], seed=3).fc.weight
    b = build_classifier("resnet18", None, CPU, [], seed=3).fc.weight
    assert torch.equal(a, b)


def test_build_classifier_refuses_unknown_layers() -> None:
    with pytest.raises(ValueError, match="unknown layers"):
        build_classifier("resnet18", None, CPU, train_layers=["layer9"], seed=0)


def _train(model: torch.nn.Module, good: torch.Tensor, defect: torch.Tensor, epochs: int = 1) -> list[dict]:
    return train_classifier(model, good, defect, CPU, epochs=epochs, batch_size=8,
                            head_learning_rate=0.01, backbone_learning_rate=0.001, weight_decay=0.0,
                            augmentations=["hflip"], seed=0)


def test_training_changes_only_trainable_weights_and_keeps_batch_norm_averages() -> None:
    model = build_classifier("resnet18", None, CPU, train_layers=["layer4"], seed=0)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    _train(model, _images(8), _images(2, seed=1))
    after = model.state_dict()
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    for name, value in before.items():
        if name in trainable:
            assert not torch.equal(value, after[name]), f"{name} did not learn"
        else:  # frozen weights and every batch norm average (running_mean, running_var)
            assert torch.equal(value, after[name]), f"{name} changed"


def test_training_separates_an_easy_case() -> None:
    """Dark "good" images and bright "defect" images: after a few epochs the new last layer
    alone ranks every bright image above every dark one."""
    dark = torch.randint(0, 80, (12, 3, 32, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    bright = torch.randint(170, 256, (4, 3, 32, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    model = build_classifier("resnet18", None, CPU, train_layers=[], seed=0)
    history = _train(model, dark, bright, epochs=15)
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    logits = predict_logits(model, torch.cat([dark, bright]), CPU).numpy()
    assert image_auroc(logits, np.array([0] * 12 + [1] * 4)) == 1.0


def test_predict_logits_does_not_depend_on_the_batch_size() -> None:
    model = build_classifier("resnet18", None, CPU, train_layers=[], seed=0)
    images = _images(5)
    torch.testing.assert_close(predict_logits(model, images, CPU, batch_size=1),
                               predict_logits(model, images, CPU, batch_size=32))


def test_save_and_load_keep_only_the_trained_weights(tmp_path: Path) -> None:
    # Without weights_dir the backbone is random; the same global seed gives both models the
    # same backbone, as the ImageNet file does in real use.
    torch.manual_seed(0)
    model = build_classifier("resnet18", None, CPU, train_layers=[], seed=0)
    _train(model, _images(8), _images(2, seed=1))
    settings = {"train_layers": [], "images": ["widget/test/dent/000.png"]}
    save_classifier(tmp_path / "c.pt", model, settings, history=[])
    saved = load_classifier(tmp_path / "c.pt", settings)
    assert set(saved["weights"]) == {"fc.weight", "fc.bias"}
    assert load_classifier(tmp_path / "c.pt", {**settings, "images": []}) is None  # other settings
    assert load_classifier(tmp_path / "missing.pt", settings) is None

    torch.manual_seed(0)
    fresh = apply_trained_weights(build_classifier("resnet18", None, CPU, [], seed=1), saved["weights"])
    images = _images(3)
    torch.testing.assert_close(predict_logits(fresh, images, CPU), predict_logits(model, images, CPU))


def test_trained_weights_are_cpu_copies() -> None:
    model = build_classifier("resnet18", None, CPU, train_layers=[], seed=0)
    weights = trained_weights(model)
    weights["fc.bias"] += 1.0
    assert not torch.equal(weights["fc.bias"], model.fc.bias.detach())
