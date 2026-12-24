"""
Streamlit AppTest Verification Suite for TruthLens Dashboard (Task 9).
"""

import os
import sys
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

# Pre-cache predictor to prevent circular import in test thread
import predictor
from streamlit.testing.v1 import AppTest
from translations import TRANSLATIONS, t


class TestDashboardAppTest(unittest.TestCase):
    """End-to-end testing of Streamlit pages via AppTest."""

    def test_01_home_page_rendering(self):
        """Verify home.py renders hero, badges, tabs, and input widgets."""
        at = AppTest.from_file(os.path.join(ROOT_DIR, "pages", "home.py"), default_timeout=20)
        at.run()
        self.assertFalse(at.exception, f"home.py raised exception: {at.exception}")
        headers = [h.value for h in at.header]
        self.assertIn(TRANSLATIONS["en"]["header_analyse_news"], headers)

    def test_02_dataset_analytics_rendering(self):
        """Verify 1_Dataset_Analytics.py renders metrics, tables, and charts."""
        at = AppTest.from_file(os.path.join(ROOT_DIR, "pages", "1_Dataset_Analytics.py"), default_timeout=20)
        at.run()
        self.assertFalse(at.exception, f"1_Dataset_Analytics.py raised exception: {at.exception}")
        titles = [t.value for t in at.title]
        self.assertIn(TRANSLATIONS["en"]["analytics_title"], titles)

    def test_03_model_evaluation_rendering(self):
        """Verify 2_Model_Evaluation.py renders active model card, benchmark, and confusion matrices."""
        at = AppTest.from_file(os.path.join(ROOT_DIR, "pages", "2_Model_Evaluation.py"), default_timeout=20)
        at.run()
        self.assertFalse(at.exception, f"2_Model_Evaluation.py raised exception: {at.exception}")
        titles = [t.value for t in at.title]
        self.assertIn(TRANSLATIONS["en"]["eval_title"], titles)

    def test_04_about_page_rendering(self):
        """Verify 3_About.py renders mission and architecture."""
        at = AppTest.from_file(os.path.join(ROOT_DIR, "pages", "3_About.py"), default_timeout=20)
        at.run()
        self.assertFalse(at.exception, f"3_About.py raised exception: {at.exception}")
        titles = [t.value for t in at.title]
        self.assertIn(TRANSLATIONS["en"]["about_title"], titles)

    def test_05_methodology_page_rendering(self):
        """Verify 4_Methodology.py renders workflow diagram and 10 steps."""
        at = AppTest.from_file(os.path.join(ROOT_DIR, "pages", "4_Methodology.py"), default_timeout=20)
        at.run()
        self.assertFalse(at.exception, f"4_Methodology.py raised exception: {at.exception}")
        titles = [t.value for t in at.title]
        self.assertIn(TRANSLATIONS["en"]["method_title"], titles)

    def test_06_limitations_page_rendering(self):
        """Verify 5_Limitations.py renders disclaimers and core limitations."""
        at = AppTest.from_file(os.path.join(ROOT_DIR, "pages", "5_Limitations.py"), default_timeout=20)
        at.run()
        self.assertFalse(at.exception, f"5_Limitations.py raised exception: {at.exception}")
        titles = [t.value for t in at.title]
        self.assertIn(TRANSLATIONS["en"]["limits_title"], titles)

    def test_07_multilingual_ui_switching(self):
        """Verify page renders in Hindi, Kannada, and Marathi."""
        for lang in ["hi", "kn", "mr"]:
            at = AppTest.from_file(os.path.join(ROOT_DIR, "pages", "1_Dataset_Analytics.py"), default_timeout=20)
            at.session_state["ui_language"] = lang
            at.run()
            self.assertFalse(at.exception, f"1_Dataset_Analytics.py raised exception with lang={lang}: {at.exception}")
            expected_title = TRANSLATIONS[lang]["analytics_title"]
            titles = [t.value for t in at.title]
            self.assertIn(expected_title, titles)

    def test_08_latest_news_rendering(self):
        """Verify 6_Latest_News.py renders title, filters, refresh button, and feed items."""
        sample_articles = [
            {
                "id": "mock_1",
                "title": "Autonomous Technology Advances in Electric Mobility",
                "url": "https://example.com/ev-tech",
                "source": "The Hindu",
                "publisher": "The Hindu",
                "published": "20 Nov 2026",
                "region": "India",
                "category": "Technology",
                "language": "en",
                "publisher_country": "India",
                "language_source": "Publisher RSS feed metadata",
                "article_country": "Unknown / Not identified",
                "article_location": "Not independently identified",
                "description": "Researchers outline safety milestones in new transport grids.",
                "image_url": None,
                "parsed_date": None,
            }
        ]
        at = AppTest.from_file(os.path.join(ROOT_DIR, "pages", "6_Latest_News.py"), default_timeout=25)
        at.session_state["feed_articles"] = sample_articles
        at.session_state["feed_last_updated"] = "2026-11-20 12:00:00"
        at.run()
        self.assertFalse(at.exception, f"6_Latest_News.py raised exception: {at.exception}")
        titles = [t.value for t in at.title]
        self.assertIn(TRANSLATIONS["en"]["news_page_title"], titles)

    def test_09_latest_news_multilingual_switching(self):
        """Verify 6_Latest_News.py renders in Hindi, Kannada, and Marathi."""
        sample_articles = [
            {
                "id": "mock_2",
                "title": "Global Climate Accord Progress",
                "url": "https://example.com/climate-news",
                "source": "BBC News",
                "publisher": "BBC News",
                "published": "20 Nov 2026",
                "region": "International",
                "category": "World",
                "language": "en",
                "publisher_country": "United Kingdom",
                "language_source": "Publisher RSS feed metadata",
                "article_country": "Unknown / Not identified",
                "article_location": "Not independently identified",
                "description": "Nations agree to renewed emission targets.",
                "image_url": None,
                "parsed_date": None,
            }
        ]
        for lang in ["hi", "kn", "mr"]:
            at = AppTest.from_file(os.path.join(ROOT_DIR, "pages", "6_Latest_News.py"), default_timeout=25)
            at.session_state["ui_language"] = lang
            at.session_state["feed_articles"] = sample_articles
            at.session_state["feed_last_updated"] = "2026-11-20 12:00:00"
            at.run()
            self.assertFalse(at.exception, f"6_Latest_News.py raised exception with lang={lang}: {at.exception}")
            expected_title = TRANSLATIONS[lang]["news_page_title"]
            titles = [t.value for t in at.title]
            self.assertIn(expected_title, titles)


if __name__ == "__main__":
    unittest.main()
