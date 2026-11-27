"""Check our metric code (src/inspection/metrics.py) against MVTec's official evaluation script.

Why: every comparison in this project rests on our metric code. MVTec publishes the script behind
the numbers in their papers, so the same anomaly maps must give the same numbers in both.

Two checks, on the test anomaly maps of the saved Stage 2 autoencoders (models/):
  A, code check: our 256 x 256 maps and masks go into both codes. Only rounding may differ.
  B, size check: the maps are scaled up (bilinear) to the original image size and compared with
     the original masks, as the official README asks. This shows how much evaluating at
     256 x 256 changes the numbers.
The official script computes image AUROC and PRO (up to FPR 0.3), not pixel AUROC.
Result: results/stage2_official_check.csv (read by notebooks/02_autoencoder.ipynb, section 5).

Not part of the tests or CI: it needs the real dataset, the trained models and code that is not
in this repository.

Setup (once):
  1. Download the evaluation code ("Download the evaluation code" on
     https://www.mvtec.com/company/research/datasets/mvtec-ad) and unpack it into data/:
         tar -xJf mvtec_ad_evaluation.tar.xz -C data/
     This gives data/mvtec_ad_evaluation/ (version 1.0, BSD licence; git-ignored, not committed).
  2. Install its two extra packages into a separate folder, not into .venv or requirements.txt:
         .venv/bin/python -m pip install --target data/official_eval_packages --no-deps \\
             tifffile==2026.3.3 tqdm==4.70.1
  3. Train the Stage 2 models (notebooks/02_autoencoder.ipynb, sections 3 and 4).

Run:
    .venv/bin/python scripts/check_official_metrics.py
About 2 minutes. Needs about 1 GB of free disk space for temporary maps in data/cache/ (deleted
at the end) and about 6 GB of memory (for screw, the official script sorts 168 million pixel
scores at full size).
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from inspection.autoencoder import ConvAutoencoder, anomaly_maps, image_scores, load_checkpoint
from inspection.config import load_config, project_path
from inspection.data import assign_subsets, index_dataset, load_category
from inspection.device import get_device, set_seed
from inspection.metrics import image_auroc, pro_auc

# Runs inside a separate Python process started with -I: neither the current folder nor
# environment variables can add code there, only the two folders passed as arguments.
_RUNNER = """
import runpy, sys
code_dir, packages_dir, *args = sys.argv[1:]
sys.path[:0] = [code_dir, packages_dir]
import generic_util  # the official helper module; evaluate_experiment imports this same object
# macOS ignores upper and lower case in file names, so read_tiff finds "002.tiff" also as
# "002.TIFF" and stops ("Found multiple files"). Look for ".tiff" only. Only the file lookup
# changes; the metric code (pro_curve_util, roc_curve_util, trapezoid) runs unchanged.
_read_tiff = generic_util.read_tiff
generic_util.read_tiff = lambda path, exts=(".tiff",): _read_tiff(path, exts)
sys.argv = ["evaluate_experiment.py", *args]
runpy.run_path(code_dir + "/evaluate_experiment.py", run_name="__main__")
"""


def check_setup(official_dir: Path, packages_dir: Path) -> None:
    """Stop early, with a clear message, if the official code or its packages are missing."""
    if not (official_dir / "evaluate_experiment.py").exists():
        sys.exit(f"Official evaluation code not found in {official_dir}. "
                 "See 'Setup' at the top of scripts/check_official_metrics.py.")
    missing = [name for name in ("tifffile", "tqdm") if not (packages_dir / name).is_dir()]
    if missing:
        sys.exit(f"Missing in {packages_dir}: {', '.join(missing)}. "
                 "See 'Setup' at the top of scripts/check_official_metrics.py.")


def remove_work_dir(work: Path) -> None:
    """Delete the temporary folder. The links to the real test folders (check A) are removed
    first, on their own, so nothing inside the dataset can ever be deleted."""
    for link in work.glob("A/dataset/*/test"):
        if link.is_symlink():
            link.unlink()
    shutil.rmtree(work, ignore_errors=True)


def stage2_test_maps(config: dict, index: pd.DataFrame, category: str,
                     device: torch.device) -> dict:
    """The 256 x 256 test anomaly maps of one category's saved Stage 2 autoencoder, with the test
    rows, the 256 x 256 masks and our own metrics.

    Uses the same settings as get_autoencoder() in notebooks/02, so only the exact model trained
    there is loaded, never one trained with other settings or images.
    """
    ae, seed, size = config["autoencoder"], config["seed"], config["image"]["resize"]
    data = load_category(index, category, size, project_path(config["paths"]["cache_dir"]),
                         config["image"]["mask_threshold"])
    rows = data["rows"]

    def names(subset: str) -> list[str]:
        return ["/".join(Path(p).parts[-3:]) for p in rows.loc[rows["subset"] == subset, "image_path"]]

    settings = {**ae, "image_size": size, "seed": seed,
                "train_images": names("train"), "val_images": names("val")}
    path = project_path(config["paths"]["models_dir"]) / f"autoencoder_{category}.pt"
    checkpoint = load_checkpoint(path, settings)
    if checkpoint is None:
        sys.exit(f"No saved model with the current settings at {path}: run notebooks/02 first.")
    set_seed(seed)
    model = ConvAutoencoder(tuple(ae["channels"]), ae["latent_channels"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()

    test = (rows["subset"] == "test").to_numpy()
    maps = anomaly_maps(model, data["images"][torch.tensor(test)], device, ae["smoothing_sigma"])
    scores, maps = image_scores(maps).numpy(), maps.numpy().astype(np.float32)
    masks = data["masks"][torch.tensor(test), 0].numpy()
    test_rows = rows[test].reset_index(drop=True)
    ours = {"image_auroc": image_auroc(scores, test_rows["label"].to_numpy()),
            "pro": pro_auc(maps, masks)}
    return {"rows": test_rows, "maps": maps, "masks": masks, "ours": ours}


def write_tiff(path: Path, array: np.ndarray) -> None:
    """A float32 map as a 32-bit float TIFF, the format the official script reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def write_small_check(work: Path, data_dir: Path, category: str, result: dict) -> None:
    """Input for check A: our 256 x 256 maps, and a small dataset folder with our 256 x 256 masks.

    The official script reads masks from <dataset>/<category>/ground_truth/ and only lists the
    file names in <dataset>/<category>/test/, so that folder is a link to the real one.
    """
    dataset = work / "A" / "dataset" / category
    dataset.mkdir(parents=True, exist_ok=True)
    (dataset / "test").symlink_to(data_dir / category / "test", target_is_directory=True)
    for row, small_map, mask in zip(result["rows"].itertuples(), result["maps"], result["masks"]):
        stem = Path(row.image_path).stem
        write_tiff(work / "A" / "maps" / category / "test" / row.defect_type / f"{stem}.tiff",
                   small_map)
        if row.label == 1:
            mask_file = dataset / "ground_truth" / row.defect_type / f"{stem}_mask.png"
            mask_file.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask.astype(np.uint8) * 255).save(mask_file)


def write_full_size_maps(maps_dir: Path, category: str, result: dict) -> None:
    """Input for check B: each map scaled up (bilinear) to the size of its original image."""
    for row, small_map in zip(result["rows"].itertuples(), result["maps"]):
        with Image.open(row.image_path) as im:
            width, height = im.size
        big = F.interpolate(torch.from_numpy(small_map)[None, None], size=(height, width),
                            mode="bilinear", align_corners=False)[0, 0].numpy()
        stem = Path(row.image_path).stem
        write_tiff(maps_dir / category / "test" / row.defect_type / f"{stem}.tiff", big)


def run_official(official_dir: Path, packages_dir: Path, dataset_dir: Path, maps_dir: Path,
                 out_dir: Path, categories: list[str]) -> dict:
    """Run the official evaluate_experiment.py in a separate, isolated Python process and return
    its metrics.json: per category "au_pro" and "classification_au_roc"."""
    command = [sys.executable, "-I", "-c", _RUNNER, str(official_dir), str(packages_dir),
               "--dataset_base_dir", str(dataset_dir), "--anomaly_maps_dir", str(maps_dir),
               "--output_dir", str(out_dir), "--evaluated_objects", *categories]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        sys.exit(f"The official script failed:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
    return json.loads((out_dir / "metrics.json").read_text())


def build_table(results: dict, small: dict, full: dict) -> pd.DataFrame:
    """One row per category plus the mean: ours and official at 256 px, official at full size."""
    rows = [{"category": category, "test_images": len(r["rows"]),
             "image_auroc_ours_256": r["ours"]["image_auroc"],
             "image_auroc_official_256": small[category]["classification_au_roc"],
             "image_auroc_official_full": full[category]["classification_au_roc"],
             "pro_ours_256": r["ours"]["pro"],
             "pro_official_256": small[category]["au_pro"],
             "pro_official_full": full[category]["au_pro"]}
            for category, r in results.items()]
    table = pd.DataFrame(rows).set_index("category")
    mean = table.mean().to_frame("mean").T
    mean["test_images"] = table["test_images"].sum()
    return pd.concat([table, mean]).rename_axis("category")


def main() -> None:
    config = load_config()
    paths = config["paths"]
    data_dir = project_path(paths["data_dir"])
    results_dir = project_path(paths["results_dir"])
    official_dir = project_path(paths["official_eval_dir"])
    packages_dir = project_path(paths["official_eval_packages"])
    work = project_path(paths["cache_dir"]) / "official_check"
    check_setup(official_dir, packages_dir)
    categories = config["categories"]
    device = get_device()
    index = assign_subsets(index_dataset(data_dir, categories),
                           config["split"]["validation_fraction"], config["seed"])

    remove_work_dir(work)  # left over from an interrupted run
    try:
        results = {}
        for category in categories:
            results[category] = stage2_test_maps(config, index, category, device)
            write_small_check(work, data_dir, category, results[category])
        print("A: the same 256 x 256 maps and masks in both codes ...", flush=True)
        small = run_official(official_dir, packages_dir, work / "A" / "dataset",
                             work / "A" / "maps", work / "A" / "metrics", categories)
        full = {}
        for category in categories:
            print(f"B: {category}, maps scaled up to the original size ...", flush=True)
            maps_dir = work / "B" / "maps"
            write_full_size_maps(maps_dir, category, results[category])
            full[category] = run_official(official_dir, packages_dir, data_dir, maps_dir,
                                          work / "B" / category, [category])[category]
            shutil.rmtree(maps_dir)  # up to 0.7 GB per category: free it before the next one
    finally:
        remove_work_dir(work)

    table = build_table(results, small, full)
    table.to_csv(results_dir / "stage2_official_check.csv")
    saved = pd.read_csv(results_dir / "stage2_autoencoder.csv", index_col="category")
    for column, ours in (("image_auroc", "image_auroc_ours_256"), ("pro", "pro_ours_256")):
        if not np.allclose(saved.loc[categories, column], table.loc[categories, ours], atol=1e-12):
            print(f"Note: our {column} differs from results/stage2_autoencoder.csv; rerun notebooks/02.")
    a_image = (table["image_auroc_ours_256"] - table["image_auroc_official_256"]).abs().max()
    a_pro = (table["pro_ours_256"] - table["pro_official_256"]).abs().max()
    b_image = (table["image_auroc_official_full"] - table["image_auroc_ours_256"]).abs().max()
    b_pro = (table["pro_official_full"] - table["pro_ours_256"]).abs().max()
    print(f"A, largest difference ours vs official: image AUROC {a_image:.0e}, PRO {a_pro:.0e}")
    print(f"B, largest change at full size: image AUROC {b_image:.4f}, PRO {b_pro:.4f}")
    print(f"Saved {results_dir / 'stage2_official_check.csv'}")


if __name__ == "__main__":
    main()
