"""A tiny stand-in for the served model, for tests and CI (Stage 5).

Why: the real models are built from MVTec images (licence: never committed) and need ImageNet
weights (a download of about 270 MB). The tests and the Postman run in CI must work without
either. The stand-in goes through exactly the same code as the real models (PatchCore,
save_serving_model, Inspector, the API), but it is built from generated random-texture images
with random backbone weights, so its scores mean nothing.

It cannot be served by mistake as a real model: its file records "no ImageNet weights", and the
Inspector refuses to load it unless it was started with random weights too (and the other way
round), see predict.weights_name.

From the command line (scripts/run_postman_tests.sh does this in CI):
    .venv/bin/python -m inspection.stand_in <folder> <category>
"""

import argparse
from pathlib import Path

import torch

from inspection.features import load_backbone
from inspection.patchcore import PatchCore
from inspection.predict import save_serving_model

SIZE = 64  # small images keep the stand-in fast on a CPU


def build_stand_in_model(folder: Path, category: str, seed: int = 0) -> dict:
    """Write <folder>/<category>.pt: a memory bank of all patches of 3 random-texture "training"
    images (ResNet-18, random weights) and a threshold from 4 other random-texture "validation"
    images (95th percentile, as for the real models).

    Returns the training images (a training image scores 0, which the tests use), the threshold
    and the validation scores.
    """
    g = torch.Generator().manual_seed(seed)
    train = torch.randint(0, 256, (3, 3, SIZE, SIZE), dtype=torch.uint8, generator=g)
    validation = torch.randint(0, 256, (4, 3, SIZE, SIZE), dtype=torch.uint8, generator=g)
    cpu = torch.device("cpu")
    model = PatchCore(load_backbone("resnet18", None, cpu), ["layer2", "layer3"], neighbourhood=3, sigma=1,
                      image_size=SIZE, device=cpu)
    model.fit(train, coreset_fraction=1.0, projection_dim=None, seed=seed)
    validation_scores = model.predict(validation)[1].numpy()
    threshold = save_serving_model(Path(folder) / f"{category}.pt", category, "resnet18", model, None,
                                   validation_scores, 95)
    return {"train": train, "threshold": threshold, "validation_scores": validation_scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write a stand-in model file (random weights) for tests and CI.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("category")
    args = parser.parse_args()
    built = build_stand_in_model(args.folder, args.category)
    print(f"stand-in model {args.folder / (args.category + '.pt')}, threshold {built['threshold']:.4f}")
