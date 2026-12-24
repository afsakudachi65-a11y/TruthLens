import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

print("1. Verifying all imports from home.py...", flush=True)
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from language_processor import LANGUAGE_NAMES, SUPPORTED_LANGUAGES, detect_language, resolve_language_selection
from model_loader import list_available_models
from ocr_processor import extract_text_from_image
from predictor import TruthLensPredictor, clean_news_text, get_cached_predictor
from translation_service import TRANSLATION_TRANSPARENCY_NOTICE, translate_to_english
from translations import DEFAULT_LANGUAGE, UI_LANGUAGES, get_current_ui_language, set_current_ui_language, t
from ui_theme import apply_truthlens_styles
from url_extractor import extract_news_from_url

print("2. Verifying get_cached_predictor returns a working TruthLensPredictor...", flush=True)
p = get_cached_predictor("best_model")
assert isinstance(p, TruthLensPredictor)
print("   Predictor type:", type(p))

print("3. Verifying predict with explanation...", flush=True)
res = p.predict("Scientists announce breakthrough discovery in renewable energy technology.", explain=True)
print("   Prediction success:", res["success"])
print("   Prediction label:", res["label"])
print("   Prediction confidence:", res["confidence"])
assert res["success"] is True

print("\nALL HOME PAGE PREDICTOR LOGIC EXECUTED CLEANLY!")
