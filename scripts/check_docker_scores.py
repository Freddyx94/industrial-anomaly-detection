"""Check the API running in Docker against the saved results of Stages 3a and 4.

scripts/check_serving.py showed that the serving code gives the saved scores on the Mac's GPU.
This check sends the same photos over HTTP to the container, where the model runs on the CPU (a
container on a Mac cannot use the Apple GPU). It answers two questions: does a different machine
(CPU instead of GPU, Linux instead of macOS) change any score or decision, and how slow is the CPU?

The rule is the same as in check_serving.py:
  - every good validation image and every test image scores within 1e-4 of its saved score;
  - every decision is the same as with the saved score.
Also measured, one photo at a time (median): inference_ms as reported by the API (scoring and
heatmap), and the full round trip as the client sees it (upload, decoding, answer).

A known edge case (first run, 2026-12-05): with 21 validation images (bottle, transistor) the 95th
percentile is exactly one validation image's score. That image lies *on* the threshold, so its
decision ("above the threshold?") can flip with a difference in the 7th digit. Such images are
listed, and test images are counted separately; the rule itself is not loosened.

Output: results/stage5_docker_check.csv (per category), results/stage5_docker_scores.csv (every
image) and MLflow experiment "stage5" (run "docker_check").

Run with the containers up (docker compose up -d), about 3 to 4 minutes:
    .venv/bin/python scripts/check_docker_scores.py
Not part of the tests or CI: it needs the real dataset and the real models.
"""

import json
import time
import urllib.request
import uuid
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from inspection.config import load_config, project_path
from inspection.tracking import delete_runs_named, start_experiment

API = "http://127.0.0.1:8000"
TOLERANCE = 1e-4
METHOD_NAMES = {"wide_resnet50_2": "PatchCore WideResNet-50-2", "resnet18": "PatchCore ResNet-18"}


def inspect_over_http(category: str, path: Path) -> dict:
    """POST /inspect with the photo file, as the Postman collection and the curl examples do.
    The form data is built by hand to avoid another library."""
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"category\"\r\n\r\n{category}\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\n"
            "Content-Type: image/png\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(f"{API}/inspect", data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def main() -> None:
    config = load_config()
    paths, backbone = config["paths"], config["serving"]["backbone"]
    data_dir, results_dir = project_path(paths["data_dir"]), project_path(paths["results_dir"])
    with urllib.request.urlopen(f"{API}/health", timeout=10) as response:
        device = json.load(response)["device"]

    validation = pd.read_csv(results_dir / "stage4_validation_scores.csv")
    validation = validation[validation["method"] == METHOD_NAMES[backbone]].assign(part="validation")
    test = pd.read_csv(results_dir / "stage3_patchcore_test_scores.csv")
    test = test[test["backbone"] == backbone].assign(part="test")
    saved = pd.concat([validation, test])[["category", "part", "image", "score"]]

    answers = []
    for category in config["categories"]:
        for _, row in saved[saved["category"] == category].iterrows():
            start = time.perf_counter()
            answer = inspect_over_http(category, data_dir / row["image"])
            answers.append({**row, "docker distance": answer["distance"], "threshold": answer["threshold"],
                            "saved decision": "defect" if row["score"] > answer["threshold"] else "good",
                            "docker decision": answer["decision"], "ms inference (API)": answer["inference_ms"],
                            "ms round trip": 1000 * (time.perf_counter() - start)})
        print(f"{category:11s} done")
    scores = pd.DataFrame(answers).rename(columns={"score": "saved score"})
    scores["difference"] = (scores["docker distance"] - scores["saved score"]).abs()
    scores["differs"] = scores["saved decision"] != scores["docker decision"]
    scores.to_csv(results_dir / "stage5_docker_scores.csv", index=False)

    rows = []
    for category, images in scores.groupby("category", sort=False):
        test_images = images["part"] == "test"
        rows.append({"category": category, "validation images": int((~test_images).sum()),
                     "test images": int(test_images.sum()), "threshold": images["threshold"].iloc[0],
                     "largest score difference": images["difference"].max(),
                     "decisions that differ": int(images["differs"].sum()),
                     "test decisions that differ": int(images.loc[test_images, "differs"].sum()),
                     "ms inference (API)": images["ms inference (API)"].median(),
                     "ms round trip": images["ms round trip"].median()})
    check = pd.DataFrame(rows).assign(device=device)
    check.to_csv(results_dir / "stage5_docker_check.csv", index=False)
    passed = bool((check["largest score difference"] <= TOLERANCE).all() and (check["decisions that differ"] == 0).all())
    print(check.round(6).to_string(index=False))
    differing = scores[scores["differs"]]
    if len(differing):
        print("decisions that differ:")
        print(differing[["image", "saved score", "docker distance", "threshold", "saved decision",
                         "docker decision"]].to_string(index=False, float_format=lambda v: f"{v:.9f}"))
    print("rule passed" if passed else "RULE FAILED")

    experiment_id = start_experiment("stage5", project_path(paths["mlflow_dir"]))
    delete_runs_named(experiment_id, "docker_check")  # keep one record: this run's
    with mlflow.start_run(run_name="docker_check"):
        mlflow.log_params({"backbone": backbone, "device": device, "api": API, "tolerance": TOLERANCE})
        for _, row in check.iterrows():
            for metric in ("largest score difference", "decisions that differ", "test decisions that differ",
                           "ms inference (API)", "ms round trip"):
                name = metric.replace(" (API)", "").replace(" ", "_")
                mlflow.log_metric(f"{name}_{row['category']}", float(row[metric]))
        mlflow.log_metric("rule_passed", float(passed))


if __name__ == "__main__":
    main()
