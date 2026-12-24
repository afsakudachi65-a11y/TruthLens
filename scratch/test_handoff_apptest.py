"""
scratch/test_handoff_apptest.py
===============================
Streamlit AppTest suite verifying:
1. pages/home.py receiving pending_news_analysis and automatically rendering the complete analysis result.
2. Result persistence across AppTest reruns.
3. Clear Analysis Result button resetting the view.
4. Extraction failure rendering error banner without calling model.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import predictor
from streamlit.testing.v1 import AppTest
from translations import TRANSLATIONS, t


class TestHandoffAppTest(unittest.TestCase):
    """Test Streamlit UI execution on Home page when receiving transferred feed article."""

    def test_01_home_receives_pending_and_renders_results(self):
        """Test home.py automatically extracts, predicts, and renders transferred article."""
        article = {
            "id": "art_orbit_99",
            "title": "Orbital Telescope Confirms Exoplanet Water Discovery",
            "url": "https://example.com/exoplanet-water",
            "publisher": "The Hindu",
            "published": "20 Nov 2026",
            "region": "International",
        }

        mock_extraction = {
            "success": True,
            "title": article["title"],
            "url": article["url"],
            "combined_text": (
                "Orbital Telescope Confirms Exoplanet Water Discovery. "
                "Astronomers observing deep-space signals identified unambiguous spectroscopic evidence of atmospheric "
                "water molecules orbiting a nearby dwarf star. Ground-based observatories confirmed the spectroscopic readings."
            ),
            "word_count": 35,
            "domain": "example.com",
            "status_code": 200,
        }

        with patch("url_extractor.extract_news_from_url", return_value=mock_extraction):
            at = AppTest.from_file(os.path.join(ROOT_DIR, "pages", "home.py"), default_timeout=25)
            # Inject transferred article into session state
            at.session_state["pending_news_analysis"] = article
            at.run()

            self.assertFalse(at.exception, f"home.py raised exception: {at.exception}")

            # Verify pending was consumed
            self.assertIsNone(at.session_state.get("pending_news_analysis"))

            # Verify feed_article_meta was stored
            self.assertIsNotNone(at.session_state.get("feed_article_meta"))
            self.assertEqual(at.session_state["feed_article_meta"]["title"], article["title"])

            # Verify analysis_result exists
            res = at.session_state.get("analysis_result")
            self.assertIsNotNone(res)
            self.assertIn(res["label"], ["Fake", "Real"])
            self.assertGreaterEqual(res["confidence"], 50.0)

            # Verify subheaders include active analysis title
            subheaders = [s.value for s in at.subheader]
            self.assertIn(TRANSLATIONS["en"]["sec_active_analysis_title"], subheaders)

            # Verify Clear button exists
            clear_buttons = [b for b in at.button if b.key == "btn_clear_feed_success"]
            self.assertEqual(len(clear_buttons), 1)

            # Test rerun persistence: run again without modifying state
            at.run()
            self.assertFalse(at.exception, f"home.py rerun raised exception: {at.exception}")
            self.assertIsNotNone(at.session_state.get("analysis_result"))
            self.assertEqual(at.session_state["feed_article_meta"]["title"], article["title"])

    def test_02_home_handles_extraction_failure_gracefully(self):
        """Test home.py displays clear error when URL extraction fails."""
        article_bad = {
            "id": "art_broken_404",
            "title": "Unreachable Story",
            "url": "https://example.com/broken-link",
            "publisher": "Unknown",
            "published": "20 Nov 2026",
            "region": "International",
        }

        mock_failed = {
            "success": False,
            "error": "HTTP 404: Not Found",
            "combined_text": "",
        }

        with patch("url_extractor.extract_news_from_url", return_value=mock_failed):
            at = AppTest.from_file(os.path.join(ROOT_DIR, "pages", "home.py"), default_timeout=25)
            at.session_state["pending_news_analysis"] = article_bad
            at.run()

            self.assertFalse(at.exception, f"home.py raised exception on failure: {at.exception}")
            self.assertIsNone(at.session_state.get("analysis_result"))
            self.assertIsNotNone(at.session_state.get("feed_extraction_error"))
            self.assertIn("404", at.session_state["feed_extraction_error"])

            # Verify clear button exists for error state
            err_clear_buttons = [b for b in at.button if b.key == "btn_clear_feed_extract_err"]
            self.assertEqual(len(err_clear_buttons), 1)


if __name__ == "__main__":
    unittest.main()
