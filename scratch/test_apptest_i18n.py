"""
Streamlit AppTest integration tests for TruthLens Global Multilingual Website Interface.
Verifies all 6 pages render cleanly in English, Hindi, Kannada, and Marathi.
"""

import os
import sys
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

# Pre-cache root predictor to avoid circular imports
import predictor
from streamlit.testing.v1 import AppTest
from translations import TRANSLATIONS, t


class TestAppTestI18n(unittest.TestCase):
    """Test full Streamlit pages under different ui_language settings."""

    def _create_app(self, relative_script_path: str, ui_lang: str = "en") -> AppTest:
        """Helper to create and initialize AppTest with specific ui_language."""
        abs_path = os.path.join(ROOT_DIR, relative_script_path)
        app = AppTest.from_file(abs_path, default_timeout=30)
        app.session_state["ui_language"] = ui_lang
        return app

    def test_home_page_rendering_all_languages(self):
        """Verify home.py renders without exceptions in en, hi, kn, and mr."""
        script = "pages/home.py"
        for lang in ["en", "hi", "kn", "mr"]:
            app = self._create_app(script, ui_lang=lang)
            app.run()
            self.assertFalse(app.exception, f"Exception on home.py with lang={lang}: {app.exception}")
            # Header check
            expected_header = TRANSLATIONS[lang]["header_analyse_news"]
            headers = [h.value for h in app.header]
            self.assertIn(
                expected_header,
                headers,
                f"Expected header '{expected_header}' not found on home.py with lang={lang}. Found: {headers}",
            )

    def test_dataset_analytics_rendering_all_languages(self):
        """Verify 1_Dataset_Analytics.py renders in en, hi, kn, and mr."""
        script = "pages/1_Dataset_Analytics.py"
        for lang in ["en", "hi", "kn", "mr"]:
            app = self._create_app(script, ui_lang=lang)
            app.run()
            self.assertFalse(app.exception, f"Exception on 1_Dataset_Analytics.py with lang={lang}: {app.exception}")
            expected_title = TRANSLATIONS[lang]["analytics_title"]
            titles = [t.value for t in app.title]
            self.assertIn(
                expected_title,
                titles,
                f"Expected title '{expected_title}' not found with lang={lang}. Found: {titles}",
            )

    def test_model_evaluation_rendering_all_languages(self):
        """Verify 2_Model_Evaluation.py renders in en, hi, kn, and mr."""
        script = "pages/2_Model_Evaluation.py"
        for lang in ["en", "hi", "kn", "mr"]:
            app = self._create_app(script, ui_lang=lang)
            app.run()
            self.assertFalse(app.exception, f"Exception on 2_Model_Evaluation.py with lang={lang}: {app.exception}")
            expected_title = TRANSLATIONS[lang]["eval_title"]
            titles = [t.value for t in app.title]
            self.assertIn(
                expected_title,
                titles,
                f"Expected title '{expected_title}' not found with lang={lang}. Found: {titles}",
            )

    def test_about_rendering_all_languages(self):
        """Verify 3_About.py renders in en, hi, kn, and mr."""
        script = "pages/3_About.py"
        for lang in ["en", "hi", "kn", "mr"]:
            app = self._create_app(script, ui_lang=lang)
            app.run()
            self.assertFalse(app.exception, f"Exception on 3_About.py with lang={lang}: {app.exception}")
            expected_title = TRANSLATIONS[lang]["about_title"]
            titles = [t.value for t in app.title]
            self.assertIn(
                expected_title,
                titles,
                f"Expected title '{expected_title}' not found with lang={lang}. Found: {titles}",
            )

    def test_methodology_rendering_all_languages(self):
        """Verify 4_Methodology.py renders in en, hi, kn, and mr."""
        script = "pages/4_Methodology.py"
        for lang in ["en", "hi", "kn", "mr"]:
            app = self._create_app(script, ui_lang=lang)
            app.run()
            self.assertFalse(app.exception, f"Exception on 4_Methodology.py with lang={lang}: {app.exception}")
            expected_title = TRANSLATIONS[lang]["method_title"]
            titles = [t.value for t in app.title]
            self.assertIn(
                expected_title,
                titles,
                f"Expected title '{expected_title}' not found with lang={lang}. Found: {titles}",
            )

    def test_limitations_rendering_all_languages(self):
        """Verify 5_Limitations.py renders in en, hi, kn, and mr."""
        script = "pages/5_Limitations.py"
        for lang in ["en", "hi", "kn", "mr"]:
            app = self._create_app(script, ui_lang=lang)
            app.run()
            self.assertFalse(app.exception, f"Exception on 5_Limitations.py with lang={lang}: {app.exception}")
            expected_title = TRANSLATIONS[lang]["limits_title"]
            titles = [t.value for t in app.title]
            self.assertIn(
                expected_title,
                titles,
                f"Expected title '{expected_title}' not found with lang={lang}. Found: {titles}",
            )

    def test_home_analysis_workflow_in_hindi(self):
        """Test full prediction flow on home.py when UI language is Hindi."""
        app = self._create_app("pages/home.py", ui_lang="hi")
        app.run()
        # Find and click sample real news button by label
        for b in app.button:
            if b.label == TRANSLATIONS["hi"]["btn_sample_real"]:
                b.click().run()
                break

        # Click analyze button
        analyze_btn = None
        for b in app.button:
            if b.key == "btn_analyze_text":
                analyze_btn = b
                break
        self.assertIsNotNone(analyze_btn, "Analyze button 'btn_analyze_text' not found")
        analyze_btn.click().run()
        self.assertFalse(app.exception, f"Inference exception in Hindi UI: {app.exception}")
        # Verify prediction header is rendered in Hindi
        expected_result_header = TRANSLATIONS["hi"]["header_analysis_result"]
        headers = [h.value for h in app.header]
        self.assertIn(expected_result_header, headers)


if __name__ == "__main__":
    unittest.main()
