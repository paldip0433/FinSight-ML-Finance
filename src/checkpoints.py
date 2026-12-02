
"""Model checkpoint utilities for FinSight experiments."""

from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

import pandas as pd
import tensorflow as tf

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBModel, Booster
from stable_baselines3.common.base_class import BaseAlgorithm

from .artifacts import ArtifactManager


def checkpoint_models(
    namespace,
    run_root,
    stage,
    selected_names
):

    root = Path(run_root).resolve()

    manager = ArtifactManager(root)

    checkpoint_id = (
        datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%SZ"
        )
        + "_" + uuid4().hex[:8]
    )

    records = []
    seen = {}

    for name in selected_names:

        obj = namespace.get(name)

        artifact_name = (
            f"{stage}_{checkpoint_id}_{name}"
        )

        status = "SKIPPED"
        details = ""
        paths = []

        try:

            if obj is None:

                details = "Object unavailable"

            elif id(obj) in seen:

                status = "ALIAS"
                details = seen[id(obj)]

            elif isinstance(obj, (XGBModel, Booster)):

                path = manager.save_xgboost(
                    obj,
                    artifact_name
                )

                paths = [path]
                status = "PASS"

            elif isinstance(obj, tf.keras.Model):

                if not obj.built or not obj.weights:

                    raise ValueError(
                        "Model has no initialized weights"
                    )

                architecture = " ".join(
                    [
                        name,
                        obj.name,
                        *[
                            layer.__class__.__name__
                            for layer in obj.layers
                        ]
                    ]
                ).lower()

                if "transformer" in architecture:

                    section = "transformer"

                elif "lstm" in architecture:

                    section = "lstm"

                else:

                    section = "other_neural_networks"

                paths = list(
                    manager.save_keras(
                        obj,
                        section,
                        artifact_name
                    )
                )

                status = "PASS"

            elif isinstance(obj, BaseAlgorithm):

                path = manager.save_ppo(
                    obj,
                    artifact_name
                )

                paths = [path]
                status = "PASS"

            elif (
                obj.__class__.__module__.startswith("arch.")
                and hasattr(obj, "params")
                and hasattr(obj, "conditional_volatility")
            ):

                paths = list(
                    manager.save_garch(
                        obj,
                        artifact_name
                    )
                )

                status = "PASS"

            elif isinstance(obj, BaseEstimator):

                check_is_fitted(obj)

                section = (
                    "preprocessing"
                    if isinstance(obj, TransformerMixin)
                    else "classical_ml"
                )

                path = manager.save_estimator(
                    obj,
                    section,
                    artifact_name
                )

                paths = [path]
                status = "PASS"

            elif isinstance(
                obj, tf.keras.callbacks.History
            ):

                path = manager.save_history(
                    obj,
                    stage,
                    artifact_name
                )

                paths = [path]
                status = "PASS"

            else:

                details = "Unsupported object type"

            if status == "PASS":

                seen[id(obj)] = name

        except Exception as error:

            status = "FAIL"

            details = (
                f"{type(error).__name__}: {error}"
            )

        records.append({
            "stage": stage,
            "checkpoint_id": checkpoint_id,
            "variable": name,
            "class": (
                type(obj).__name__
                if obj is not None else ""
            ),
            "status": status,
            "files": "; ".join(
                path.relative_to(root).as_posix()
                for path in paths
            ),
            "details": details
        })

        print(f"[{status}] {name}")

    manifest = pd.DataFrame(records)

    report_dir = root / "reports" / "checkpoints"

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest.to_csv(
        report_dir /
        f"{stage}_{checkpoint_id}.csv",
        index=False
    )

    return manifest
