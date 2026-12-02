
"""Persistent artifact management for FinSight experiments."""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import pickle
import joblib
import pandas as pd


class ArtifactManager:

    def __init__(self, project_root):

        self.root = Path(project_root).resolve()

        self.registry = (
            self.root / "reports" /
            "artifact_registry.jsonl"
        )

        self.registry.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    def _path(self, category, section, filename):

        path = (
            self.root / category /
            section / filename
        ).resolve()

        if not path.is_relative_to(self.root):
            raise ValueError("Invalid artifact path")

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if path.exists():
            raise FileExistsError(
                f"Artifact already exists: {path}"
            )

        return path

    @staticmethod
    def checksum(path):

        digest = hashlib.sha256()

        with open(path, "rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):
                digest.update(chunk)

        return digest.hexdigest()

    def _register(self, path, artifact_type):

        path = Path(path)

        record = {
            "path": path.relative_to(
                self.root
            ).as_posix(),
            "type": artifact_type,
            "size_bytes": path.stat().st_size,
            "sha256": self.checksum(path),
            "created_at_utc": datetime.now(
                timezone.utc
            ).isoformat()
        }

        with open(
            self.registry,
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(record) + "\n"
            )

        return path

    def save_dataframe(
        self, dataframe, section, name, index=False
    ):

        path = self._path(
            "results", section, f"{name}.csv"
        )

        dataframe.to_csv(path, index=index)

        return self._register(path, "dataframe")

    def save_figure(
        self, figure, section, name, dpi=200
    ):

        path = self._path(
            "figures", section, f"{name}.png"
        )

        figure.savefig(
            path,
            dpi=dpi,
            bbox_inches="tight"
        )

        return self._register(path, "figure")

    def save_json(self, data, section, name):

        path = self._path(
            "configs", section, f"{name}.json"
        )

        with open(
            path, "w", encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=2,
                allow_nan=False
            )

        return self._register(path, "configuration")

    def save_estimator(
        self, estimator, section, name
    ):

        path = self._path(
            "models", section, f"{name}.joblib"
        )

        joblib.dump(
            estimator,
            path,
            compress=3
        )

        return self._register(path, "estimator")

    def save_xgboost(self, model, name):

        path = self._path(
            "models", "xgboost", f"{name}.json"
        )

        model.save_model(str(path))

        return self._register(path, "xgboost")

    def save_keras(self, model, section, name):

        model_path = self._path(
            "models", section, f"{name}.keras"
        )

        weights_path = self._path(
            "models", section,
            f"{name}.weights.h5"
        )

        model.save(str(model_path))

        model.save_weights(str(weights_path))

        self._register(model_path, "keras_model")
        self._register(weights_path, "keras_weights")

        return model_path, weights_path

    def save_garch(self, result, name):

        model_path = self._path(
            "models", "garch", f"{name}.pkl"
        )

        params_path = self._path(
            "models", "garch",
            f"{name}_parameters.csv"
        )

        with open(model_path, "wb") as file:

            pickle.dump(
                result,
                file,
                protocol=pickle.HIGHEST_PROTOCOL
            )

        result.params.to_csv(
            params_path,
            header=["estimate"]
        )

        self._register(model_path, "garch_model")
        self._register(params_path, "garch_parameters")

        return model_path, params_path

    def save_ppo(self, model, name):

        path = self._path(
            "models", "ppo", f"{name}.zip"
        )

        model.save(str(path))

        return self._register(path, "ppo_model")

    def save_history(self, history, section, name):

        values = (
            history.history
            if hasattr(history, "history")
            else history
        )

        return self.save_dataframe(
            pd.DataFrame(values),
            section,
            name
        )
