"""
model_loader.py
===============
Modular utility for loading and saving trained machine learning models,
TF-IDF vectorizers, and associated metadata for TruthLens.
"""

import os
import joblib
from typing import Dict, Any, Tuple, Optional


MODELS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "corrected_v5"
)


def get_model_path(model_name: str) -> str:
    """Return the filesystem path for a given model artifact."""
    if not model_name.endswith(".joblib"):
        model_name = f"{model_name}.joblib"
    return os.path.join(MODELS_DIR, model_name)


def save_artifact(artifact: Any, filename: str) -> str:
    """
    Save a model, vectorizer, or pipeline to disk.
    
    Args:
        artifact: Object to serialize.
        filename: Target filename.
        
    Returns:
        Full path to the saved file.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = get_model_path(filename)
    joblib.dump(artifact, path)
    return path


_ARTIFACT_CACHE: Dict[str, Any] = {}


def clear_artifact_cache() -> None:
    """Clear the in-memory artifact cache."""
    _ARTIFACT_CACHE.clear()


def load_artifact(filename: str, use_cache: bool = True) -> Any:
    """
    Load a serialized model, vectorizer, or pipeline from disk.
    Cached in memory to prevent repeated disk I/O and unpickling overhead.

    Args:
        filename: Artifact name or filename.
        use_cache: Whether to use/populate the in-memory cache.

    Returns:
        Deserialized artifact.

    Raises:
        FileNotFoundError: If artifact is not present.
    """
    path = get_model_path(filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Artifact '{filename}' not found at '{path}'. "
            "Please train the model first using train.py."
        )
    if use_cache and path in _ARTIFACT_CACHE:
        return _ARTIFACT_CACHE[path]

    artifact = joblib.load(path)
    if use_cache:
        _ARTIFACT_CACHE[path] = artifact
    return artifact


try:
    import streamlit as st

    @st.cache_resource(show_spinner=False)
    def get_cached_pipeline(model_name: str) -> Any:
        """Streamlit-level resource cache for model pipeline artifacts."""
        return load_artifact(model_name, use_cache=True)
except Exception:
    def get_cached_pipeline(model_name: str) -> Any:
        return load_artifact(model_name, use_cache=True)


def list_available_models() -> Dict[str, bool]:
    """
    Check which model artifacts are currently available in the models directory.
    
    Returns:
        Dict mapping model key to availability boolean.
    """
    expected_models = {
        "logistic_regression": "logistic_regression.joblib",
        "multinomial_nb": "multinomial_nb.joblib",
        "linear_svm": "linear_svm.joblib",
        "best_model": "best_model.joblib",
    }
    return {
        key: os.path.exists(get_model_path(fname))
        for key, fname in expected_models.items()
    }

