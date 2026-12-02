
"""Experimental run inventory and integrity verification."""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import pandas as pd


ARTIFACT_TYPES = {
    ".csv": "tabular_data",
    ".png": "figure",
    ".jpg": "figure",
    ".jpeg": "figure",
    ".svg": "figure",
    ".pdf": "document",
    ".keras": "keras_model",
    ".h5": "neural_network_weights",
    ".joblib": "estimator",
    ".pkl": "serialized_model",
    ".zip": "archive",
    ".json": "configuration",
    ".npy": "numpy_array",
    ".npz": "numpy_archive",
    ".parquet": "tabular_data",
    ".py": "python_source",
    ".ipynb": "notebook"
}


def file_checksum(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def finalize_run(run_root):

    root = Path(run_root).resolve()

    if not root.is_dir():

        raise FileNotFoundError(root)

    report_dir = root / "reports"

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest_path = (
        report_dir / "run_artifact_manifest.csv"
    )

    summary_path = (
        report_dir / "run_summary.json"
    )

    excluded = {
        manifest_path,
        summary_path
    }

    records = []

    for path in sorted(root.rglob("*")):

        if not path.is_file():
            continue

        if path.is_symlink():
            continue

        if path in excluded:
            continue

        if any(
            part.startswith(".")
            or part == "__pycache__"
            for part in path.relative_to(root).parts
        ):
            continue

        extension = path.suffix.lower()

        if extension not in ARTIFACT_TYPES:
            continue

        records.append({
            "path": path.relative_to(
                root
            ).as_posix(),
            "artifact_type": ARTIFACT_TYPES[
                extension
            ],
            "extension": extension,
            "size_bytes": path.stat().st_size,
            "sha256": file_checksum(path)
        })

    manifest = pd.DataFrame(
        records,
        columns=[
            "path",
            "artifact_type",
            "extension",
            "size_bytes",
            "sha256"
        ]
    )

    manifest.to_csv(
        manifest_path,
        index=False
    )

    summary = {
        "run_id": root.name,
        "finalized_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_artifacts": len(manifest),
        "total_size_bytes": int(
            manifest["size_bytes"].sum()
        ),
        "artifact_counts": {
            str(key): int(value)
            for key, value in
            manifest["artifact_type"]
            .value_counts().items()
        }
    }

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2
        )

    return manifest, summary


def verify_run(run_root):

    root = Path(run_root).resolve()

    manifest = pd.read_csv(
        root / "reports/run_artifact_manifest.csv"
    )

    records = []

    for _, row in manifest.iterrows():

        path = (root / row["path"]).resolve()

        if not path.is_relative_to(root):

            status = "INVALID PATH"

        elif not path.is_file():

            status = "MISSING"

        elif file_checksum(path) != row["sha256"]:

            status = "CHECKSUM MISMATCH"

        else:

            status = "PASS"

        records.append({
            "path": row["path"],
            "status": status
        })

    return pd.DataFrame(
        records,
        columns=["path", "status"]
    )
