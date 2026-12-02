"""MLflow setup: every training run is logged to one local database.

Why MLflow: after a few dozen runs nobody remembers which settings gave which result. MLflow
stores, per run, the settings (params), the numbers (metrics, e.g. the loss after every epoch)
and files (artifacts, e.g. heatmap figures), and shows them side by side in a web page.

Where: everything goes to the folder in config.yaml (paths.mlflow_dir, git-ignored): the
database mlflow.db and the artifacts/ folder. To browse, run from the project root:
    mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
and open http://127.0.0.1:5000.
"""

from pathlib import Path

import mlflow


def start_experiment(name: str, mlflow_dir: Path) -> str:
    """Point MLflow at mlflow_dir and select (or create) the experiment `name`.

    An experiment is a folder of runs, e.g. one per stage. Returns its id.
    Why a database file instead of plain folders: MLflow 3 only keeps developing its database
    backend; SQLite needs no server, it is a single file.
    """
    mlflow_dir = Path(mlflow_dir)
    mlflow_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_dir / 'mlflow.db'}")
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(
            name, artifact_location=(mlflow_dir / "artifacts").as_uri())
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


def delete_runs_named(experiment_id: str, run_name: str) -> int:
    """Soft-delete every earlier run called run_name in the experiment; returns how many.

    Why: a notebook that only *evaluates* saved models (Stage 4) logs its results again on every
    run. Calling this just before mlflow.start_run(run_name=...) keeps one record per name, the
    newest. Soft-deleted runs stay in the database and can be restored in the MLflow UI.
    experiment_id is the value start_experiment returns.
    """
    runs = mlflow.search_runs([experiment_id], filter_string=f"attributes.run_name = '{run_name}'",
                              output_format="list")
    for run in runs:
        mlflow.delete_run(run.info.run_id)
    return len(runs)
