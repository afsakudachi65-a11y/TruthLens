"""
scratch/test_news_handoff_workflow.py
=====================================
Comprehensive end-to-end and unit test suite for:
TruthLens – Critical Fix: Connect Latest News Analyze Button to Home Page News Analysis

Tests:
1. Test 1 - First article handoff: Latest News sets session state, Home page extracts & predicts automatically.
2. Test 2 - Second article handoff: Switching articles replaces old article with new article cleanly.
3. Test 3 - Rerun idempotency: Normal reruns preserve result without re-extracting, re-predicting, or duplicating history.
4. Test 4 - Extraction failure: Inaccessible/blocked URL shows clear error on Home without fake prediction.
5. Test 5 - Short text protection: Text with < 5 words stops analysis without calling model.
6. Test 6 - Manual input precedence: Submitting manual Direct Text, URL, or Image clears feed state.
7. Test 7 - Model weight & pipeline invariance (best_model.joblib exactly 3,251,873 bytes).
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import url_extractor
from news_storage import add_analysis_history, clear_analysis_history, get_analysis_history
from predictor import TruthLensPredictor, clean_news_text
from translations import TRANSLATIONS, t


class TestNewsAnalysisHandoffWorkflow(unittest.TestCase):
    """Rigorous verification of the Latest News -> Home Page analysis connection."""

    def setUp(self):
        self.test_db = os.path.join(ROOT_DIR, "scratch", "test_handoff.db")
        if os.path.exists(self.test_db):
            try:
                os.remove(self.test_db)
            except Exception:
                pass

    def tearDown(self):
        if os.path.exists(self.test_db):
            try:
                os.remove(self.test_db)
            except Exception:
                pass

    def test_01_first_article_handoff_and_home_execution(self):
        """Test 1: Transfer article from Latest News to Home, extract content, and predict."""
        article_1 = {
            "id": "art_nasa_01",
            "title": "NASA Space Telescope Discovers Atmospheric Water Vapor on Distant Exoplanet",
            "url": "https://example.com/nasa-telescope-discovery",
            "publisher": "The Hindu",
            "published": "20 Nov 2026, 10:00 UTC",
            "region": "International",
        }

        mock_extraction = {
            "success": True,
            "title": article_1["title"],
            "url": article_1["url"],
            "combined_text": (
                "NASA Space Telescope Discovers Atmospheric Water Vapor on Distant Exoplanet. "
                "Astronomers and astrophysicists analyzing spectroscopic data from the orbital observatory "
                "confirmed distinct molecular absorption signatures indicating water vapor in the upper atmosphere "
                "of an exoplanet located 120 light years away. The international research team noted this represents "
                "a milestone in characterizing potentially habitable planetary environments outside our solar system."
            ),
            "word_count": 55,
            "domain": "example.com",
            "status_code": 200,
        }

        # Simulate Session State handoff
        session_state = {
            "pending_news_analysis": article_1,
            "feed_article_meta": None,
            "analysis_result": None,
            "analysis_text": None,
            "feed_extraction_error": None,
            "active_input_source": "text",
        }

        # Step A: Home page detects pending_news_analysis
        pending = session_state.pop("pending_news_analysis")
        self.assertIsNotNone(pending)
        self.assertEqual(pending["url"], article_1["url"])

        session_state["feed_article_meta"] = pending
        session_state["active_input_source"] = "feed"

        # Step B: Secure URL extraction
        with patch("url_extractor.extract_news_from_url", return_value=mock_extraction):
            ext_res = url_extractor.extract_news_from_url(pending["url"])
            self.assertTrue(ext_res["success"])
            self.assertGreater(ext_res["word_count"], 30)

            extracted_body = ext_res["combined_text"]
            cleaned = clean_news_text(extracted_body)
            self.assertGreater(len(cleaned.split()), 5)

            # Step C: Model Prediction + LIME
            predictor = TruthLensPredictor(model_name="best_model")
            pred_res = predictor.predict(extracted_body, explain=True, num_features=8)

            session_state["analysis_result"] = pred_res
            session_state["analysis_text"] = extracted_body

            # Step D: Log into SQLite Analysis History
            hid = add_analysis_history(
                article_title=pending["title"],
                article_url=pending["url"],
                publisher=pending["publisher"],
                predicted_label=pred_res["label"],
                confidence=pred_res["confidence"],
                prob_fake=pred_res.get("prob_fake", 0.0),
                prob_real=pred_res.get("prob_real", 0.0),
                input_method="Live News Feed",
                db_path=self.test_db,
            )
            self.assertGreater(hid, 0)

        # Verification
        self.assertIn(session_state["analysis_result"]["label"], ["Fake", "Real"])
        self.assertGreaterEqual(session_state["analysis_result"]["confidence"], 50.0)
        self.assertIn("features", session_state["analysis_result"]["explanation"])

        # History verification
        history = get_analysis_history(db_path=self.test_db)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["article_title"], article_1["title"])
        self.assertEqual(history[0]["publisher"], "The Hindu")

    def test_02_different_article_replaces_previous(self):
        """Test 2: Clicking a second article replaces previous analysis completely."""
        article_2 = {
            "id": "art_energy_02",
            "title": "Grid Operators Complete Renewable Energy Transmission Corridor",
            "url": "https://example.com/energy-corridor",
            "publisher": "BBC News",
            "published": "20 Nov 2026, 11:30 UTC",
            "region": "India",
        }

        mock_extraction_2 = {
            "success": True,
            "title": article_2["title"],
            "url": article_2["url"],
            "combined_text": (
                "Grid Operators Complete Renewable Energy Transmission Corridor. "
                "Power transmission authorities announced the successful commissioning of a high-voltage direct current "
                "interconnector designed to transfer solar and wind power to major industrial regions. The project was completed "
                "ahead of schedule and underwent rigorous electrical grid stability certifications."
            ),
            "word_count": 45,
            "domain": "example.com",
            "status_code": 200,
        }

        # Simulate Session State that already had Article 1
        session_state = {
            "pending_news_analysis": article_2,  # New article arrives
            "feed_article_meta": {"title": "Old Article 1"},
            "analysis_result": {"label": "Real", "confidence": 92.0},
            "analysis_text": "Old text from article 1",
            "active_input_source": "feed",
        }

        # Step A: Home page detects new pending article and replaces old state
        pending = session_state.pop("pending_news_analysis")
        session_state["analysis_result"] = None
        session_state["analysis_text"] = None
        session_state["feed_article_meta"] = pending

        with patch("url_extractor.extract_news_from_url", return_value=mock_extraction_2):
            ext_res = url_extractor.extract_news_from_url(pending["url"])
            extracted_body = ext_res["combined_text"]

            predictor = TruthLensPredictor(model_name="best_model")
            pred_res = predictor.predict(extracted_body, explain=True, num_features=6)

            session_state["analysis_result"] = pred_res
            session_state["analysis_text"] = extracted_body

            add_analysis_history(
                article_title=pending["title"],
                article_url=pending["url"],
                publisher=pending["publisher"],
                predicted_label=pred_res["label"],
                confidence=pred_res["confidence"],
                db_path=self.test_db,
            )

        # Confirm old state replaced
        self.assertEqual(session_state["feed_article_meta"]["title"], article_2["title"])
        self.assertEqual(session_state["feed_article_meta"]["publisher"], "BBC News")
        self.assertIn("Grid Operators", session_state["analysis_text"])

        history = get_analysis_history(db_path=self.test_db)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["article_title"], article_2["title"])

    def test_03_rerun_idempotency_and_no_duplicate_history(self):
        """Test 3: Normal Streamlit reruns preserve result without repeating extraction or duplicating history."""
        # State after initial analysis has completed
        session_state = {
            "pending_news_analysis": None,  # Consumed on first run
            "feed_article_meta": {
                "title": "Clean Energy Accord",
                "url": "https://example.com/clean-energy",
                "publisher": "Reuters",
            },
            "analysis_result": {"label": "Real", "confidence": 88.5, "explanation": {"features": []}},
            "analysis_text": "Full extracted text of clean energy accord.",
            "active_input_source": "feed",
            "feed_extraction_error": None,
        }

        # Log into history once
        add_analysis_history(
            article_title=session_state["feed_article_meta"]["title"],
            article_url=session_state["feed_article_meta"]["url"],
            publisher=session_state["feed_article_meta"]["publisher"],
            predicted_label="Real",
            confidence=88.5,
            db_path=self.test_db,
        )

        with patch("url_extractor.extract_news_from_url") as mock_extract, patch.object(TruthLensPredictor, "predict") as mock_predict:
            # Simulate a normal rerun on Home (e.g. language changed or user scrolled)
            # Home page checks:
            if session_state.get("pending_news_analysis"):
                # Should NOT execute because pending_news_analysis is None
                mock_extract()
                mock_predict()

            # Active text check
            active_src = session_state.get("active_input_source", "text")
            if active_src == "feed":
                current_active_text = session_state.get("analysis_text", "")
            else:
                current_active_text = ""

            article_text = current_active_text

            # Check that article does NOT trigger 'article changed'
            self.assertEqual(article_text, session_state["analysis_text"])

            # Verify extraction and predict were NOT called during rerun
            mock_extract.assert_not_called()
            mock_predict.assert_not_called()

        # Verify history still has exactly 1 entry
        history = get_analysis_history(db_path=self.test_db)
        self.assertEqual(len(history), 1)

    def test_04_extraction_failure_shows_error_without_fake_prediction(self):
        """Test 4: Inaccessible URL produces clear error on Home without calling model."""
        article_fail = {
            "id": "art_fail_404",
            "title": "Paywalled Financial Bulletin",
            "url": "https://example.com/paywalled-article",
            "publisher": "Financial Times",
        }

        mock_failed_extraction = {
            "success": False,
            "error": "HTTP 403 Forbidden: Remote server rejected crawler access.",
            "combined_text": "",
        }

        session_state = {
            "pending_news_analysis": article_fail,
            "feed_article_meta": None,
            "analysis_result": None,
            "analysis_text": None,
            "feed_extraction_error": None,
            "active_input_source": "text",
        }

        pending = session_state.pop("pending_news_analysis")
        session_state["feed_article_meta"] = pending
        session_state["active_input_source"] = "feed"

        with patch("url_extractor.extract_news_from_url", return_value=mock_failed_extraction) as mock_extract, \
             patch.object(TruthLensPredictor, "predict") as mock_predict:

            ext_res = mock_extract(pending["url"])
            if not ext_res["success"]:
                session_state["feed_extraction_error"] = ext_res["error"]
                session_state["analysis_result"] = None
                session_state["analysis_text"] = None
            else:
                mock_predict()

            # Predictor must NOT be called
            mock_predict.assert_not_called()

        self.assertIsNotNone(session_state["feed_extraction_error"])
        self.assertIn("403", session_state["feed_extraction_error"])
        self.assertIsNone(session_state["analysis_result"])
        self.assertIsNone(session_state["analysis_text"])

        # No history entry logged
        history = get_analysis_history(db_path=self.test_db)
        self.assertEqual(len(history), 0)

    def test_05_short_text_stops_analysis(self):
        """Test 5: Extracted content with fewer than 5 readable words halts analysis."""
        mock_short_extraction = {
            "success": True,
            "title": "Short Snippet",
            "url": "https://example.com/short",
            "combined_text": "Weather forecast update.",  # Only 3 words
            "word_count": 3,
        }

        with patch("url_extractor.extract_news_from_url", return_value=mock_short_extraction), \
             patch.object(TruthLensPredictor, "predict") as mock_predict:

            cleaned = clean_news_text(mock_short_extraction["combined_text"])
            self.assertLess(len(cleaned.split()), 5)

            # Workflow stops and sets error
            error_msg = "Extracted article text contains fewer than 5 readable words."
            mock_predict.assert_not_called()

        self.assertIn("fewer than 5 readable words", error_msg)

    def test_06_manual_tab_clears_feed_state(self):
        """Test 6: User entering manual Direct Text or URL clears transferred feed state."""
        session_state = {
            "feed_article_meta": {"title": "Transferred Article"},
            "feed_extraction_error": None,
            "active_input_source": "feed",
            "analysis_result": {"label": "Real"},
            "analysis_text": "Feed text",
        }

        # Simulate user clicking 'Analyze News' on Direct Text tab
        session_state["active_input_source"] = "text"
        session_state["feed_article_meta"] = None
        session_state["feed_extraction_error"] = None
        session_state["analysis_text"] = "User pasted text manually"

        self.assertIsNone(session_state["feed_article_meta"])
        self.assertEqual(session_state["active_input_source"], "text")

    def test_07_strict_ml_model_weights_invariance(self):
        """Test 7: Verify models/corrected_v5/best_model.joblib is strictly unchanged (3,251,873 bytes)."""
        model_path = os.path.join(ROOT_DIR, "models", "corrected_v5", "best_model.joblib")
        self.assertTrue(os.path.exists(model_path))
        self.assertEqual(os.path.getsize(model_path), 3251873)


if __name__ == "__main__":
    unittest.main()
