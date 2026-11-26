"""Model factory, SMOTE training, and no-SMOTE ablation training."""

from typing import Any
import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.config import MODEL_ARTIFACT_PATH, MODEL_CONFIGS
from src.preprocessor import PreprocessorState

_ESTIMATOR_CLASSES = {
    "LogisticRegression": LogisticRegression,
    "DecisionTreeClassifier": DecisionTreeClassifier,
    "RandomForestClassifier": RandomForestClassifier,
    "GradientBoostingClassifier": GradientBoostingClassifier,
}


def build_models() -> dict[str, Any]:
    """Instantiate the four configured classifiers with fixed random seeds."""
    models: dict[str, Any] = {}
    for name, cfg in MODEL_CONFIGS.items():
        cls = _ESTIMATOR_CLASSES[cfg["class"]]
        models[name] = cls(**cfg["params"])
    return models


def train_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_names: list[str] | None = None,
) -> dict[str, Any]:
    """Fit configured models on the provided training arrays."""
    models = build_models()
    if model_names is not None:
        models = {name: models[name] for name in model_names}

    for model in models.values():
        model.fit(X_train, y_train)
    return models


def save_model_bundle(
    best_model_name: str,
    best_model: Any,
    state: PreprocessorState,
    feature_importance: dict[str, float],
    path: Any = MODEL_ARTIFACT_PATH,
) -> None:
    """Persist trained model, preprocessing state, and importance metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "best_model_name": best_model_name,
        "model": best_model,
        "preprocessor_state": state,
        "feature_importance": feature_importance,
    }
    joblib.dump(bundle, path)


def load_model_bundle(path: Any = MODEL_ARTIFACT_PATH) -> dict[str, Any]:
    """Load persisted model bundle for UC1 applicant prediction."""
    if not path.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {path}. Run scripts/run_pipeline.py first."
        )
    return joblib.load(path)

