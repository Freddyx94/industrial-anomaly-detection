"""A fine-tuned ResNet as a good/defect classifier (Stage 3b): "what if we had a few labelled
defects?"

Why this comparison: PatchCore (Stage 3a) never sees a defect. A factory often has a handful of
photos of real defects. Here a pretrained ResNet-18 learns from those few defects plus the good
training images, and outputs one number per image: how likely it is to be defective.

Where the training defects come from: MVTec has defect photos only in the test set, so a fixed,
stratified part of it (defects_per_type images of every defect type) trains the classifier. This
is the one place where the test set trains a model (CLAUDE.md, Stage 3b). Those images are
removed from the evaluation of *every* method, so all methods are scored on exactly the same
remaining images, and no method is scored on an image the classifier has seen.
"""

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from inspection.features import load_backbone, to_imagenet_input

AUGMENTATIONS = ("hflip", "vflip", "rot90")
TRAIN, EVAL = "train", "eval"


# --- The split: which test defects train the classifier -------------------------------------

def image_ids(rows: pd.DataFrame) -> list[str]:
    """category/split/defect_type/file for each row, e.g. "bottle/test/broken_large/000.png":
    the key of every per-image score file in results/, so scores of different methods can be
    matched image by image."""
    return ["/".join(Path(p).parts[-4:]) for p in rows["image_path"]]


def pick_training_defects(rows: pd.DataFrame, defects_per_type: int, seed: int) -> pd.Series:
    """True (aligned with rows) for the test defects that train the classifier:
    defects_per_type images of every defect type, drawn at random with seed.

    rows: the index rows of one category (all splits). Why stratified: with so few training
    defects, a purely random pick could miss a defect type completely, or take most of them from
    one type. Taking the same number from every type means every type is seen in training. Every
    type must keep at least one image, so that it is still part of the evaluation.
    """
    if rows["category"].nunique() != 1:
        raise ValueError("pick_training_defects works on one category at a time")
    picked = pd.Series(False, index=rows.index)
    defects = rows[(rows["split"] == "test") & (rows["label"] == 1)]
    rng = np.random.default_rng(seed)
    for defect_type, group in defects.groupby("defect_type", sort=True):
        if len(group) <= defects_per_type:
            raise ValueError(f"{defect_type}: {len(group)} images, so taking {defects_per_type} "
                             "for training would leave none for evaluation")
        positions = rng.choice(len(group), size=defects_per_type, replace=False)
        picked.loc[group.index[positions]] = True
    return picked


def make_splits(index: pd.DataFrame, categories: list[str], defects_per_type: int,
                seeds: list[int]) -> pd.DataFrame:
    """The table of all splits: one row per (category, split, test image), with the columns
    category, split (= the seed), image, label, defect_type and part ("train" or "eval").

    Why several splits: with 2 defects per type, which images happen to be picked can matter as
    much as the method, so the whole comparison is repeated on several picks. Each category draws
    from a fresh generator with the same seed (as in data.assign_subsets), so one category's
    pick does not change when another category is added.
    """
    tables = []
    for category in categories:
        rows = index[index["category"] == category]
        test = rows[rows["split"] == "test"]
        for seed in seeds:
            picked = pick_training_defects(rows, defects_per_type, seed)
            tables.append(pd.DataFrame({
                "category": category,
                "split": seed,
                "image": image_ids(test),
                "label": test["label"].to_numpy(),
                "defect_type": test["defect_type"].to_numpy(),
                "part": np.where(picked.loc[test.index].to_numpy(), TRAIN, EVAL),
            }))
    return pd.concat(tables, ignore_index=True)


# --- The model ------------------------------------------------------------------------------

def build_classifier(backbone: str, weights_dir: Path | None, device: torch.device,
                     train_layers: list[str], seed: int) -> nn.Module:
    """A pretrained ResNet with its last layer replaced by a single output (the defect logit).
    Only the new last layer ("fc") and the stages named in train_layers will learn.

    Why replace the last layer: ImageNet's last layer scores 1,000 ImageNet classes; we need one
    number. The new layer starts from random weights (seeded, so every run starts the same).
    Why freeze the rest: the early layers detect edges and textures, which are useful as they
    are. With 6 to 10 defect photos, every weight that is allowed to change is a chance to
    memorise those photos instead of learning what a defect looks like.
    train_layers=[] trains only the new last layer (the "frozen" version); ["layer4"] also
    adapts the last stage of the network (the main version).
    """
    model = load_backbone(backbone, weights_dir, device)
    torch.manual_seed(seed)
    model.fc = nn.Linear(model.fc.in_features, 1).to(device)
    stages = {name for name, _ in model.named_children()}
    unknown = set(train_layers) - stages
    if unknown:
        raise ValueError(f"unknown layers {sorted(unknown)}; the network has {sorted(stages)}")
    learning = {*train_layers, "fc"}
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.split(".")[0] in learning
    return model.eval()


# --- Training -------------------------------------------------------------------------------

def augment(images: torch.Tensor, operations: list[str], generator: torch.Generator) -> torch.Tensor:
    """A randomly flipped or turned copy of each image (N, C, H, W). Each flip is applied to each
    image with probability 1/2; rot90 turns each image by a random multiple of 90 degrees.

    Why only these: they move pixels without changing any pixel value, so they cannot paint
    anything that looks like a defect (no blur, no colour change, no filled-in corners). Which
    of them are safe depends on the product, so the list is set per category in config.yaml:
    a turned transistor would look like the "misplaced" defect, a mirrored screw has a
    left-handed thread.
    """
    unknown = set(operations) - set(AUGMENTATIONS)
    if unknown:
        raise ValueError(f"unknown augmentations {sorted(unknown)}; choose from {AUGMENTATIONS}")
    n = len(images)

    def per_image(choice: torch.Tensor) -> torch.Tensor:  # (N,) bool -> broadcasts over C, H, W
        return choice.to(images.device).view(n, 1, 1, 1)

    out = images
    if "hflip" in operations:
        out = torch.where(per_image(torch.rand(n, generator=generator) < 0.5), out.flip(-1), out)
    if "vflip" in operations:
        out = torch.where(per_image(torch.rand(n, generator=generator) < 0.5), out.flip(-2), out)
    if "rot90" in operations:
        if images.shape[-1] != images.shape[-2]:
            raise ValueError("rot90 needs square images")
        turns = torch.randint(0, 4, (n,), generator=generator)
        base = out
        for k in (1, 2, 3):
            out = torch.where(per_image(turns == k), torch.rot90(base, k, dims=(-2, -1)), out)
    return out


def balanced_batches(n_good: int, n_defect: int, batch_size: int,
                     generator: torch.Generator) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """One epoch as a list of (good indices, defect indices): every good image once, in random
    order, and each batch with as many defect images, drawn at random with replacement.

    Why: with 188 to 288 good images and 6 to 10 defects, plain shuffling would put about one
    defect in every 30 images, and calling everything "good" would already be 97% right. Half
    good, half defect makes both classes count equally in the loss. The price is that every
    defect photo is shown many times per epoch; augmentation makes each showing a little
    different.
    """
    if batch_size < 2 or batch_size % 2:
        raise ValueError("batch_size must be an even number, half good and half defect")
    half = batch_size // 2
    order = torch.randperm(n_good, generator=generator)
    batches = []
    for start in range(0, n_good, half):
        good = order[start:start + half]
        batches.append((good, torch.randint(0, n_defect, (len(good),), generator=generator)))
    return batches


def train_classifier(model: nn.Module, good_images: torch.Tensor, defect_images: torch.Tensor,
                     device: torch.device, *, epochs: int, batch_size: int,
                     head_learning_rate: float, backbone_learning_rate: float,
                     weight_decay: float, augmentations: list[str], seed: int,
                     on_epoch: Callable[[dict], None] | None = None) -> list[dict]:
    """Train the classifier for a fixed number of epochs on balanced, augmented batches; returns
    one dict per epoch (loss, accuracy on the training batches, time).

    good_images, defect_images: uint8 (N, 3, H, W); label 0 and 1. Moved to the device once.
    - Loss: binary cross-entropy on the logit, the two-class form of Stage 1's cross-entropy:
      -log(p) for a defect, -log(1 - p) for a good image, with p = sigmoid(logit).
    - Two learning rates (AdamW): the new last layer starts from random weights and needs larger
      steps; pretrained weights only need small changes, and large steps would wipe out what
      they learned on ImageNet.
    - The model stays in eval mode throughout. In a ResNet that only affects batch norm: it keeps
      its ImageNet averages instead of re-estimating them from batches of 32 images that repeat
      the same few defects. Gradients still flow, and every trainable weight still learns.
    - No early stopping: it would need defect images to check on, and the only ones left are the
      evaluation images, which must not decide anything.
    """
    head = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("fc.")]
    body = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc.")]
    groups = [{"params": head, "lr": head_learning_rate}]
    if body:
        groups.append({"params": body, "lr": backbone_learning_rate})
    optimizer = torch.optim.AdamW(groups, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)  # same batches and augmentations every run
    good, defect = good_images.to(device), defect_images.to(device)

    model.eval()
    history: list[dict] = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        total_loss, correct, seen = 0.0, 0, 0
        for good_index, defect_index in balanced_batches(len(good), len(defect), batch_size, generator):
            x = torch.cat([good[good_index.to(device)], defect[defect_index.to(device)]])
            x = to_imagenet_input(augment(x, augmentations, generator), device)
            y = torch.cat([torch.zeros(len(good_index)), torch.ones(len(defect_index))]).to(device)
            logits = model(x).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct += ((logits > 0).float() == y).sum().item()
            seen += len(y)
        row = {"epoch": epoch, "train_loss": total_loss / seen, "train_accuracy": correct / seen,
               "seconds": time.perf_counter() - start}
        history.append(row)
        if on_epoch:
            on_epoch(row)
    return history


# --- Scoring, saving ------------------------------------------------------------------------

@torch.no_grad()
def predict_logits(model: nn.Module, images: torch.Tensor, device: torch.device,
                   batch_size: int = 32) -> torch.Tensor:
    """Defect logits (N,) on the CPU for uint8 images; the probability is sigmoid(logit).

    Why rank images by logits, not probabilities: in 32-bit floats, sigmoid rounds every logit
    from about 17 upwards to exactly 1.0, so confident images would tie, and ties change the
    AUROC. Logits are in the same order as the probabilities, without the rounding.
    """
    model.eval()
    out = [model(to_imagenet_input(images[i:i + batch_size], device)).squeeze(1).cpu()
           for i in range(0, len(images), batch_size)]
    return torch.cat(out)


def trained_weights(model: nn.Module) -> dict[str, torch.Tensor]:
    """CPU copies of the weights that training changes (the new last layer and train_layers).

    Why only these: all other weights are the ImageNet weights already stored in
    models/pretrained/. For ResNet-18 with layer4 trained this is 34 MB instead of 45 MB per
    model, and 2 KB for the frozen version. Batch norm averages are not needed either: they
    stay at their ImageNet values (eval mode).
    """
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def apply_trained_weights(model: nn.Module, weights: dict[str, torch.Tensor]) -> nn.Module:
    """Put saved trained weights into a model from build_classifier (same settings)."""
    result = model.load_state_dict(weights, strict=False)
    if result.unexpected_keys:
        raise ValueError(f"weights the model does not have: {result.unexpected_keys[:3]}")
    return model.eval()


def save_classifier(path: Path, model: nn.Module, settings: dict, history: list[dict],
                    run_id: str | None = None) -> None:
    """Save the trained weights with the settings and training images they came from, the
    history per epoch and the MLflow run, as for the Stage 2 checkpoints."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": trained_weights(model), "settings": settings, "history": history,
                "run_id": run_id}, path)


def load_classifier(path: Path, settings: dict) -> dict | None:
    """The saved classifier, but only if it was trained with exactly these settings (including
    the list of training images); otherwise None, and the caller trains again. A changed
    setting can never silently reuse old weights."""
    path = Path(path)
    if not path.exists():
        return None
    saved = torch.load(path, weights_only=True)  # weights_only: plain data, no code
    if not isinstance(saved, dict) or saved.get("settings") != settings:
        return None
    return saved
