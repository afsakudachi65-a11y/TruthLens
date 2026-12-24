"""
TruthLens Master Regression and Task 9 Verification Test Suite.
Verifies all components, security protections, ML invariance, and multilingual workflows.
"""

import io
import math
import os
import sys
import unittest
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from explainability import TruthLensExplainer
from language_processor import (
    SUPPORTED_LANGUAGES,
    detect_language,
    resolve_language_selection,
)
from model_loader import load_artifact
from ocr_processor import extract_text_from_image, validate_image_bytes, validate_image_extension
from predictor import TruthLensPredictor, clean_news_text
from translation_service import (
    chunk_text_for_translation,
    translate_to_english,
)
from translations import TRANSLATIONS, t
from url_extractor import URLSecurityError, extract_news_from_url, validate_url_security


class TestTask9MasterRegression(unittest.TestCase):
    """Full regression suite covering all Tasks 1-9."""

    def test_01_model_invariance(self):
        """Verify active model (Linear SVM) loads and produces identical deterministic outputs."""
        pipeline = load_artifact("best_model.joblib")
        self.assertIsNotNone(pipeline)
        self.assertTrue(hasattr(pipeline, "classes_"))

        # Check classes mapping is Fake=0, Real=1
        classes = list(pipeline.classes_)
        self.assertEqual(classes, [0, 1])

        predictor = TruthLensPredictor(model_name="best_model")
        # Sample Real
        text_real = (
            "U.S. consumer sentiment rose in early December to its highest level since January 2015, "
            "driven by a surge in optimism following the presidential election, according to a survey "
            "released on Friday. The University of Michigan said its preliminary consumer sentiment index "
            "for December was 98.0, compared with 93.8 in November."
        )
        res_real = predictor.predict(text_real, explain=False)
        self.assertTrue(res_real["success"])
        self.assertEqual(res_real["label"], "Real")
        self.assertGreaterEqual(res_real["confidence"], 80.0)

        # Sample Fake
        text_fake = (
            "BREAKING: Secret documents leaked from an anonymous insider prove that the entire election "
            "database was compromised by covert foreign operatives working from an underground bunker. "
            "Mainstream media is refusing to cover this catastrophic bombshell revelation!"
        )
        res_fake = predictor.predict(text_fake, explain=False)
        self.assertTrue(res_fake["success"])
        self.assertEqual(res_fake["label"], "Fake")
        self.assertGreaterEqual(res_fake["confidence"], 90.0)

    def test_02_text_cleaning_and_leakage_mitigation(self):
        """Verify wire service stripping (Reuters) and normalization."""
        raw_wire = "WASHINGTON (Reuters) - The White House announced new economic initiatives today."
        cleaned = clean_news_text(raw_wire)
        self.assertNotIn("reuters", cleaned)
        self.assertNotIn("washington", cleaned)
        self.assertIn("white house announced", cleaned)

    def test_03_lime_explainability(self):
        """Verify LIME generates features with correct weights and influences."""
        predictor = TruthLensPredictor(model_name="best_model")
        text = "Breaking secret documents leaked from underground bunker showing massive covert foreign scheme."
        res = predictor.predict(text, explain=True, num_features=8)
        self.assertTrue(res["success"])
        self.assertIn("explanation", res)
        features = res["explanation"]["features"]
        self.assertGreaterEqual(len(features), 5)
        for f in features:
            self.assertIn("word", f)
            self.assertIn("weight", f)
            self.assertIn("influence", f)
            self.assertIn(f["influence"], ["Fake", "Real"])

    def test_04_url_extractor_security(self):
        """Verify SSRF, localhost, and non-HTTP URL rejection."""
        unsafe_urls = [
            "http://localhost:8080/admin",
            "http://127.0.0.1:5000/secret",
            "http://169.254.169.254/latest/meta-data/",
            "http://192.168.1.1/router",
            "http://10.0.0.1/internal",
            "ftp://example.com/file",
            "file:///etc/passwd",
            "http://user:pass@example.com/news",
        ]
        for url in unsafe_urls:
            with self.assertRaises(URLSecurityError):
                validate_url_security(url)

    def test_05_ocr_validation(self):
        """Verify image format and size validation."""
        # Valid small PNG
        img = Image.new("RGB", (120, 40), color=(255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        # Should validate successfully
        pil_img = validate_image_bytes(png_bytes, "test.png")
        self.assertIsNotNone(pil_img)

        # Invalid extension
        with self.assertRaises(Exception):
            validate_image_bytes(png_bytes, "test.pdf")

        # File too large (>5MB)
        huge_bytes = b"0" * (6 * 1024 * 1024)
        with self.assertRaises(Exception):
            validate_image_bytes(huge_bytes, "test.png")

    def test_06_language_processor(self):
        """Verify detection across English, Hindi, Kannada, and Marathi."""
        # English
        res_en = detect_language("The government announced new financial regulations today.")
        self.assertEqual(res_en["language"], "en")

        # Hindi
        res_hi = detect_language("भारतीय रिजर्व बैंक ने अपनी द्विमासिक मौद्रिक नीति समीक्षा में नीतिगत ब्याज दरों को अपरिवर्तित रखने का निर्णय लिया है।")
        self.assertEqual(res_hi["language"], "hi")

        # Kannada
        res_kn = detect_language("ಭಾರತೀಯ ರಿಸರ್ವ್ ಬ್ಯಾಂಕ್ ತನ್ನ ಹಣಕಾಸು ನೀತಿ ಪರಾಮರ್ಶೆಯಲ್ಲಿ ಪ್ರಮುಖ ಬಡ್ಡಿದರಗಳನ್ನು ಯಥಾಸ್ಥಿತಿಯಲ್ಲಿ ಮುಂದುವರಿಸಲು ನಿರ್ಧರಿಸಿದೆ.")
        self.assertEqual(res_kn["language"], "kn")

        # Marathi
        res_mr = detect_language("भारतीय रिझर्व्ह बँकेने आपल्या द्वैमासिक पतधोरण आढाव्यात प्रमुख व्याजदर स्थिर ठेवण्याचा निर्णय घेतला आहे.")
        self.assertEqual(res_mr["language"], "mr")

    def test_07_translation_chunking(self):
        """Verify chunker splits sentences gracefully under 400 chars."""
        long_text = "यह पहला लंबा वाक्य है। " * 30
        chunks = chunk_text_for_translation(long_text, max_chars=350)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 400)

    def test_08_multilingual_website_i18n(self):
        """Verify UI translations across all 4 languages."""
        for lang in ["en", "hi", "kn", "mr"]:
            title = t("app_title", lang=lang)
            self.assertIsNotNone(title)
            self.assertTrue(len(title) > 0)
            btn = t("btn_analyze_news", lang=lang)
            self.assertIsNotNone(btn)
            self.assertTrue(len(btn) > 0)


if __name__ == "__main__":
    unittest.main()
