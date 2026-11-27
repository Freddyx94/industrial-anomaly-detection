"""MLflow setup: runs land in the given folder, and a second call reuses the experiment."""

from pathlib import Path

import mlflow

from inspection.tracking import start_experiment


def test_runs_are_stored_in_the_given_folder(tmp_path: Path) -> None:
    folder = tmp_path / "mlruns"
    experiment_id = start_experiment("test", folder)
    with mlflow.start_run() as run:
        mlflow.log_param("latent_channels", 32)
        mlflow.log_metric("val_loss", 0.01, step=1)
    assert (folder / "mlflow.db").is_file()
    assert start_experiment("test", folder) == experiment_id  # reused, not created twice
    stored = mlflow.get_run(run.info.run_id)
    assert stored.data.params == {"latent_channels": "32"}
    assert stored.data.metrics == {"val_loss": 0.01}
    assert Path(stored.info.artifact_uri.removeprefix("file://")).is_relative_to(folder)
