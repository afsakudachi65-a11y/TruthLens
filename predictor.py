"""
predictor.py
============
Inference and explanation pipeline for TruthLens.
Handles text cleaning, vectorization, classification, and LIME explanations.
"""

import copy
import hashlib
import json
import os
import re
from typing import Any, Dict, Optional
from model_loader import MODELS_DIR, load_artifact
from explainability import TruthLensExplainer


CLASS_NAMES = {0: "Fake", 1: "Real"}

_PREDICTION_RESULT_CACHE: Dict[str, Dict[str, Any]] = {}
_MAX_PREDICTION_CACHE_SIZE = 250


def clear_prediction_cache() -> None:
    """Clear in-memory prediction cache."""
    _PREDICTION_RESULT_CACHE.clear()


def clean_news_text(text: str) -> str:
    """
    Standard text cleaner for training and live inference.
    
    1. Removes source signatures (e.g. 'WASHINGTON (Reuters) - ...' or '(Reuters)')
       to prevent the classifier from memorizing publisher attributions as shortcuts.
    2. Removes URLs, web links, and email addresses.
    3. Normalizes whitespace and converts text to lowercase.
    4. Strips non-alphanumeric characters while preserving word tokens.
    """
    if not isinstance(text, str):
        text = str(text or "")
        
    # Remove leading wire-service headers (e.g. "WASHINGTON (Reuters) - ")
    text = re.sub(r"^.{0,80}\((?:reuters|ap|afp)\)\s*[-–—]?\s*", " ", text, flags=re.IGNORECASE)
    # Remove standalone wire agency tags
    text = re.sub(r"\b(reuters|associated press|afp)\b", " ", text, flags=re.IGNORECASE)
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)
    # Convert to lowercase
    text = text.lower()
    # Remove non-alphabet characters
    text = re.sub(r"[^a-z\s]", " ", text)
    # Second pass: catch "reuters" concatenated without spaces after cleanup
    text = re.sub(r"reuters", " ", text)
    # Collapse multiple whitespaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


class TruthLensPredictor:
    """
    Production-grade predictor integrating trained models with LIME explainability.
    """

    def __init__(self, model_name: str = "best_model"):
        self.model_name = model_name
        self.pipeline = None
        self.load_model(model_name)

    def load_model(self, model_name: str):
        """Load specified model pipeline."""
        self.model_name = model_name
        self.pipeline = load_artifact(model_name)
        classes = [int(class_id) for class_id in self.pipeline.classes_]
        if classes != [0, 1]:
            raise ValueError(
                f"Active model classes must be [0, 1] (Fake, Real); got {classes}."
            )
        vectorizer = getattr(self.pipeline, "named_steps", {}).get("tfidf")
        if vectorizer is None or vectorizer.preprocessor is not clean_news_text:
            raise ValueError(
                "The active model must use clean_news_text as its TF-IDF "
                "preprocessor so prediction and LIME use identical text handling."
            )
        config_path = os.path.join(MODELS_DIR, "model_config.json")
        with open(config_path, "r", encoding="utf-8") as config_file:
            config = json.load(config_file)
        if config.get("target_mapping") != {"0": "Fake", "1": "Real"}:
            raise ValueError(
                f"Active model configuration has an unexpected label mapping: "
                f"{config.get('target_mapping')}"
            )
        class_names = [CLASS_NAMES[class_id] for class_id in classes]
        self.explainer = TruthLensExplainer(class_names=class_names)

    def _predict_proba_for_lime(self, texts: list[str]):
        """Use the pipeline's fitted preprocessing and calibrated probabilities."""
        return self.pipeline.predict_proba([str(text) for text in texts])

    def predict(
        self,
        text: str,
        explain: bool = True,
        num_features: int = 10,
        num_samples: int = 500,
    ) -> dict[str, Any]:
        """
        Run fake news detection and explanation on input text.

        Args:
            text: Raw input news text or headline + body.
            explain: Whether to run LIME word explanation.
            num_features: Number of top features to explain.
            num_samples: Number of perturbed samples used by LIME.

        Returns:
            Dictionary with label, probabilities, confidence, and LIME attributions.
        """
        raw_text = str(text or "")
        if not raw_text.strip():
            return {
                "error": "Input text is empty. Please enter a headline or article.",
                "success": False
            }

        # Check prediction cache
        text_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        cache_key = f"{self.model_name}:{explain}:{num_features}:{num_samples}:{text_hash}"
        if cache_key in _PREDICTION_RESULT_CACHE:
            return copy.deepcopy(_PREDICTION_RESULT_CACHE[cache_key])

        cleaned = clean_news_text(raw_text)
        if not cleaned:
            return {
                "error": "Text contains no valid words after preprocessing.",
                "success": False
            }
        if len(cleaned.split()) < 5:
            return {
                "error": (
                    "This article is too short for a meaningful analysis. "
                    "Please provide at least 5 words after text cleaning."
                ),
                "success": False
            }

        # The fitted TF-IDF preprocessor cleans both ordinary and LIME-perturbed text.
        classes = [int(class_id) for class_id in self.pipeline.classes_]
        probs = self.pipeline.predict_proba([raw_text])[0]
        class_probabilities = {
            class_id: float(probs[index]) for index, class_id in enumerate(classes)
        }
        pred_class = int(self.pipeline.predict([raw_text])[0])
        label = CLASS_NAMES[pred_class]
        p_fake = class_probabilities[0]
        p_real = class_probabilities[1]
        confidence = class_probabilities[pred_class]

        result = {
            "success": True,
            "label": label,
            "prediction_code": pred_class,
            "class_name": label,
            "confidence": round(confidence * 100, 2),
            "prob_fake": round(p_fake * 100, 2),
            "prob_real": round(p_real * 100, 2),
            "model_used": self.model_name,
            "explanation": None
        }

        if explain:
            try:
                lime_res = self.explainer.explain_instance(
                    text=raw_text,
                    predict_proba_fn=self._predict_proba_for_lime,
                    num_features=num_features,
                    num_samples=num_samples,
                    class_index=pred_class,
                    top_labels=len(classes),
                )
            except Exception as error:
                result["explanation_error"] = (
                    f"{type(error).__name__}: {error}"
                )
            else:
                result["explanation"] = lime_res

        # Store in prediction cache
        if len(_PREDICTION_RESULT_CACHE) >= _MAX_PREDICTION_CACHE_SIZE:
            first_k = next(iter(_PREDICTION_RESULT_CACHE))
            _PREDICTION_RESULT_CACHE.pop(first_k, None)
        _PREDICTION_RESULT_CACHE[cache_key] = copy.deepcopy(result)

        return result


try:
    import streamlit as st

    @st.cache_resource(show_spinner=False)
    def get_cached_predictor(model_name: str = "best_model") -> TruthLensPredictor:
        """
        Streamlit cached resource provider for TruthLensPredictor.
        Maintains a singleton TruthLensPredictor per model across all reruns and user sessions.
        """
        return TruthLensPredictor(model_name=model_name)
except Exception:
    _PREDICTOR_CACHE: dict[str, TruthLensPredictor] = {}

    def get_cached_predictor(model_name: str = "best_model") -> TruthLensPredictor:
        """Fallback in-memory cache for standalone scripts and test suites."""
        if model_name not in _PREDICTOR_CACHE:
            _PREDICTOR_CACHE[model_name] = TruthLensPredictor(model_name=model_name)
        return _PREDICTOR_CACHE[model_name]


