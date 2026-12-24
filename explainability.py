"""Local, model-agnostic word explanations for TruthLens predictions."""

import hashlib
import html
import re
from typing import Any, Callable, Dict

from lime.lime_text import LimeTextExplainer

_LIME_EXPLANATION_CACHE: Dict[str, Dict[str, Any]] = {}


def clear_explanation_cache() -> None:
    """Clear in-memory LIME explanation cache."""
    _LIME_EXPLANATION_CACHE.clear()


class TruthLensExplainer:
    """Create local LIME explanations with the active model's class ordering."""

    def __init__(
        self,
        class_names: list[str] | None = None,
        random_state: int = 42,
    ):
        if class_names is None:
            class_names = ["Fake", "Real"]
        if class_names != ["Fake", "Real"]:
            raise ValueError("LIME class names must follow model order: Fake, Real.")
        self.class_names = class_names
        self.explainer = LimeTextExplainer(
            class_names=self.class_names,
            random_state=random_state,
            bow=False,
        )

    def _highlight_text(self, text: str, features: list[dict[str, Any]]) -> str:
        feature_by_word = {
            feature["word"].casefold(): feature
            for feature in features
            if feature["word"].strip()
        }
        terms = sorted(feature_by_word, key=len, reverse=True)
        if not terms:
            return f'<div style="white-space:pre-wrap">{html.escape(text)}</div>'

        pattern = re.compile(
            r"(?<!\w)(" + "|".join(re.escape(term) for term in terms) + r")(?!\w)",
            flags=re.IGNORECASE,
        )
        colors = {
            "Fake": ("#FEE2E2", "#991B1B"),
            "Real": ("#D1FAE5", "#065F46"),
        }
        parts = []
        cursor = 0
        for match in pattern.finditer(text):
            parts.append(html.escape(text[cursor : match.start()]))
            feature = feature_by_word[match.group(0).casefold()]
            background, foreground = colors[feature["influence"]]
            title = (
                f'{feature["influence"]} contribution: '
                f'{feature["weight"]:+.4f}'
            )
            parts.append(
                f'<mark title="{html.escape(title, quote=True)}" '
                f'style="background:{background};color:{foreground};'
                f'padding:1px 3px;border-radius:3px">'
                f"{html.escape(match.group(0))}</mark>"
            )
            cursor = match.end()
        parts.append(html.escape(text[cursor:]))
        return (
            '<div style="white-space:pre-wrap;line-height:1.7">'
            + "".join(parts)
            + "</div>"
        )

    def explain_instance(
        self,
        text: str,
        predict_proba_fn: Callable[[list[str]], Any],
        num_features: int = 10,
        num_samples: int = 500,
        class_index: int = 0,
        top_labels: int = 2,
    ) -> dict[str, Any]:
        """Explain the prediction and return per-class features and display data."""
        if class_index not in range(len(self.class_names)):
            raise ValueError(f"Unsupported explanation class index: {class_index}")
        if num_features < 1:
            raise ValueError("num_features must be at least 1.")
        if num_samples < 1:
            raise ValueError("num_samples must be at least 1.")
        if top_labels < 1 or top_labels > len(self.class_names):
            raise ValueError(
                f"top_labels must be between 1 and {len(self.class_names)}."
            )

        cache_key = hashlib.sha256(
            f"{text}:{num_features}:{num_samples}:{class_index}:{top_labels}".encode("utf-8")
        ).hexdigest()
        if cache_key in _LIME_EXPLANATION_CACHE:
            return _LIME_EXPLANATION_CACHE[cache_key]

        explanation = self.explainer.explain_instance(
            text_instance=text,
            classifier_fn=predict_proba_fn,
            num_features=num_features,
            num_samples=num_samples,
            top_labels=top_labels,
        )
        class_explanations = {}
        for index in explanation.available_labels():
            class_name = self.class_names[index]
            other_class_name = self.class_names[1 - index]
            features = []
            for word, weight in explanation.as_list(label=index):
                rounded_weight = round(float(weight), 4)
                features.append(
                    {
                        "word": word,
                        "weight": rounded_weight,
                        "influence": (
                            class_name if weight > 0 else other_class_name
                        ),
                        "abs_weight": abs(rounded_weight),
                    }
                )
            features.sort(key=lambda feature: feature["abs_weight"], reverse=True)
            class_explanations[class_name] = {
                "class_index": index,
                "features": features,
            }

        predicted_class_name = self.class_names[class_index]
        predicted_features = class_explanations[predicted_class_name]["features"]
        result = {
            "features": predicted_features,
            "class_explanations": class_explanations,
            "highlighted_html": self._highlight_text(text, predicted_features),
            "html": explanation.as_html(),
            "available_classes": self.class_names,
            "explanation_class_index": class_index,
            "explanation_class_name": predicted_class_name,
            "parameters": {
                "num_features": num_features,
                "num_samples": num_samples,
                "top_labels": top_labels,
                "class_names": self.class_names,
            },
        }
        _LIME_EXPLANATION_CACHE[cache_key] = result
        return result
