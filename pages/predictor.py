"""Compatibility imports for the shared TruthLens prediction implementation."""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import predictor as _root

CLASS_NAMES = _root.CLASS_NAMES
TruthLensPredictor = _root.TruthLensPredictor
clean_news_text = _root.clean_news_text
get_cached_predictor = _root.get_cached_predictor
clear_prediction_cache = getattr(_root, "clear_prediction_cache", lambda: None)

__all__ = [
    "CLASS_NAMES",
    "TruthLensPredictor",
    "clean_news_text",
    "get_cached_predictor",
    "clear_prediction_cache",
]
