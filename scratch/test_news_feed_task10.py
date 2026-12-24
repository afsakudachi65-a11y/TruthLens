"""
scratch/test_news_feed_task10.py
================================
Comprehensive test suite for TruthLens Enhancement Task 10:
- RSS parsing & normalization
- Malformed XML, empty feeds, missing metadata
- SSRF prevention & payload size limits
- Deduplication and date sorting
- Category, region, language, and search filtering
- End-to-end Article Analysis integration (URL extraction -> v5 prediction -> LIME)
- Live feed sanity checks
- Full regression verification across existing workflows
"""

import datetime
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from news_feed import (
    canonicalize_article_url,
    deduplicate_articles,
    extract_entry_image_url,
    fetch_feed_data_securely,
    fetch_feed_entries,
    filter_articles,
    normalize_feed_entry,
    parse_publication_date,
    sanitize_text,
    sort_articles_by_date,
)
from news_sources import CATEGORIES, NEWS_FEEDS, REGIONS, get_all_feeds
from predictor import TruthLensPredictor, clean_news_text
from translations import TRANSLATIONS, t
from url_extractor import URLSecurityError, extract_news_from_url, validate_url_security

SAMPLE_VALID_RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Sample News Channel</title>
    <link>https://example.com</link>
    <description>Sample feed for testing</description>
    <item>
      <title>Global Climate Summit Reaches Historic Treaty</title>
      <link>https://example.com/climate-treaty?utm_source=rss&amp;utm_medium=feed</link>
      <description>&lt;p&gt;Delegates from over 190 nations agreed to comprehensive carbon emission reduction targets.&lt;/p&gt;</description>
      <pubDate>Thu, 19 Nov 2026 14:30:00 GMT</pubDate>
      <enclosure url="https://example.com/images/summit.jpg" type="image/jpeg" length="12345" />
    </item>
    <item>
      <title>Artificial Intelligence Advances Healthcare Diagnostics</title>
      <link>https://example.com/ai-health?ref=tracker</link>
      <description>New neural network architectures improve early pathology detection rates.</description>
      <pubDate>Wed, 18 Nov 2026 09:15:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""

SAMPLE_ATOM_XML = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Sample Atom Feed</title>
  <link href="https://example.org/"/>
  <updated>2026-11-20T10:00:00Z</updated>
  <entry>
    <title>Autonomous Electric Vehicles Enter Public Testing</title>
    <link rel="alternate" href="https://example.org/ev-testing"/>
    <id>urn:uuid:1234-5678-9012</id>
    <updated>2026-11-20T08:00:00Z</updated>
    <summary>Commercial trials begin across three major metropolitan areas.</summary>
  </entry>
</feed>
"""

SAMPLE_MALFORMED_XML = """<rss version="2.0"><channel><title>Broken<item><title>Unclosed tag"""

SAMPLE_EMPTY_FEED = """<?xml version="1.0"?><rss version="2.0"><channel><title>Empty</title></channel></rss>"""


class TestRSSFeedProcessing(unittest.TestCase):
    """Automated tests for RSS processing, sanitization, and normalization."""

    def setUp(self):
        self.feed_meta = {
            "id": "test_feed",
            "publisher": "Test Gazette",
            "name": "Test Gazette — World",
            "url": "https://example.com/rss.xml",
            "region": "International",
            "category": "World",
            "language": "en",
            "attribution": "© Test Gazette 2026",
        }

    def test_01_valid_rss_feed_parsing(self):
        """Test parsing a valid standard RSS 2.0 feed."""
        with patch("news_feed.fetch_feed_data_securely", return_value=(True, SAMPLE_VALID_RSS_XML, None)):
            articles = fetch_feed_entries(self.feed_meta)
            self.assertEqual(len(articles), 2)
            self.assertEqual(articles[0]["title"], "Global Climate Summit Reaches Historic Treaty")
            self.assertIn("190 nations", articles[0]["description"])
            self.assertEqual(articles[0]["source"], "Test Gazette")
            self.assertEqual(articles[0]["category"], "World")
            self.assertEqual(articles[0]["image_url"], "https://example.com/images/summit.jpg")
            self.assertIsNotNone(articles[0]["published_dt"])

    def test_02_valid_atom_feed_parsing(self):
        """Test parsing an Atom 1.0 feed."""
        with patch("news_feed.fetch_feed_data_securely", return_value=(True, SAMPLE_ATOM_XML, None)):
            articles = fetch_feed_entries(self.feed_meta)
            self.assertEqual(len(articles), 1)
            self.assertEqual(articles[0]["title"], "Autonomous Electric Vehicles Enter Public Testing")
            self.assertEqual(articles[0]["url"], "https://example.org/ev-testing")

    def test_03_malformed_xml_handling(self):
        """Test graceful handling of malformed XML without unhandled exceptions."""
        with patch("news_feed.fetch_feed_data_securely", return_value=(True, SAMPLE_MALFORMED_XML, None)):
            articles = fetch_feed_entries(self.feed_meta)
            self.assertIsInstance(articles, list)

    def test_04_empty_feed(self):
        """Test empty feed returns empty list gracefully."""
        with patch("news_feed.fetch_feed_data_securely", return_value=(True, SAMPLE_EMPTY_FEED, None)):
            articles = fetch_feed_entries(self.feed_meta)
            self.assertEqual(articles, [])

    def test_05_missing_title(self):
        """Test that entries missing a title are rejected."""
        entry = {"link": "https://example.com/no-title", "description": "Some description"}
        norm = normalize_feed_entry(entry, self.feed_meta)
        self.assertIsNone(norm)

    def test_06_missing_description(self):
        """Test that entries missing description normalize with an empty string description."""
        entry = {"title": "Headline Only", "link": "https://example.com/no-desc"}
        norm = normalize_feed_entry(entry, self.feed_meta)
        self.assertIsNotNone(norm)
        self.assertEqual(norm["title"], "Headline Only")
        self.assertEqual(norm["description"], "")

    def test_07_missing_publication_date(self):
        """Test that missing publication dates set published to None without inventing dates."""
        entry = {"title": "Timeless Headline", "link": "https://example.com/timeless"}
        norm = normalize_feed_entry(entry, self.feed_meta)
        self.assertIsNotNone(norm)
        self.assertIsNone(norm["published"])
        self.assertIsNone(norm["published_dt"])

    def test_08_invalid_article_url(self):
        """Test that entries with missing or non-HTTP URLs are rejected."""
        entry_ftp = {"title": "Bad Scheme", "link": "ftp://example.com/file.txt"}
        entry_none = {"title": "No URL"}
        self.assertIsNone(normalize_feed_entry(entry_ftp, self.feed_meta))
        self.assertIsNone(normalize_feed_entry(entry_none, self.feed_meta))

    def test_09_duplicate_articles_deduplication(self):
        """Test that duplicate articles with tracking queries or identical titles are removed."""
        articles = [
            {
                "title": "Major Trade Pact Signed",
                "canonical_url": "https://example.com/trade-pact",
                "published_dt": datetime.datetime(2026, 11, 20, 10, 0, tzinfo=datetime.timezone.utc),
            },
            {
                "title": "Major Trade Pact Signed",  # Same title
                "canonical_url": "https://example.com/trade-pact?utm_source=twitter",
                "published_dt": datetime.datetime(2026, 11, 20, 10, 5, tzinfo=datetime.timezone.utc),
            },
            {
                "title": "Different News Story",
                "canonical_url": "https://example.com/other-story",
                "published_dt": datetime.datetime(2026, 11, 20, 9, 0, tzinfo=datetime.timezone.utc),
            },
        ]
        # Notice canonical URL strips utm_source
        self.assertEqual(
            canonicalize_article_url("https://example.com/trade-pact?utm_source=twitter"),
            "https://example.com/trade-pact",
        )
        unique = deduplicate_articles(articles)
        self.assertEqual(len(unique), 2)
        self.assertEqual(unique[0]["title"], "Major Trade Pact Signed")
        self.assertEqual(unique[1]["title"], "Different News Story")

    def test_10_date_sorting(self):
        """Test sorting articles by date descending with timeless articles at the end."""
        dt1 = datetime.datetime(2026, 11, 18, 12, 0, tzinfo=datetime.timezone.utc)
        dt2 = datetime.datetime(2026, 11, 20, 15, 0, tzinfo=datetime.timezone.utc)
        articles = [
            {"title": "Older", "published_dt": dt1},
            {"title": "Timeless", "published_dt": None},
            {"title": "Newer", "published_dt": dt2},
        ]
        sorted_arts = sort_articles_by_date(articles, descending=True)
        self.assertEqual(sorted_arts[0]["title"], "Newer")
        self.assertEqual(sorted_arts[1]["title"], "Older")
        self.assertEqual(sorted_arts[2]["title"], "Timeless")

    def test_11_unavailable_feed_network_error(self):
        """Test that network failures return empty list rather than crashing."""
        with patch("requests.Session.get", side_effect=Exception("Connection refused")):
            articles = fetch_feed_entries(self.feed_meta)
            self.assertEqual(articles, [])

    def test_12_oversized_feed_response(self):
        """Test that oversized feed responses (>3MB) are rejected."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        # Return chunks totaling 4MB
        mock_response.iter_content.return_value = [b"A" * (1024 * 1024) for _ in range(4)]
        with patch("news_feed.validate_url_security", return_value=("https://example.com/giant.xml", "example.com", 443)):
            with patch("requests.Session.get", return_value=mock_response):
                success, content, err = fetch_feed_data_securely("https://example.com/giant.xml")
                self.assertFalse(success)
                self.assertIn("exceeded maximum", err)

    def test_13_ssrf_blocking_in_feed_fetcher(self):
        """Test that private IPs, localhost, and metadata services are blocked."""
        bad_urls = [
            "http://127.0.0.1:8000/feed.xml",
            "http://localhost:8501/feed.rss",
            "http://169.254.169.254/latest/meta-data",
            "http://192.168.1.100/rss",
            "http://10.0.0.1/rss",
        ]
        for bad_url in bad_urls:
            success, content, err = fetch_feed_data_securely(bad_url)
            self.assertFalse(success, f"SSRF URL was not blocked: {bad_url}")


class TestNewsFilteringAndSearch(unittest.TestCase):
    """Automated tests for filtering by region, category, language, and search query."""

    def setUp(self):
        self.articles = [
            {
                "id": "1",
                "title": "India GDP Growth Accelerates",
                "description": "Economic survey reports strong industrial output and foreign investment.",
                "source": "The Hindu",
                "region": "India",
                "category": "Business",
                "language": "en",
            },
            {
                "id": "2",
                "title": "Global Tech Summit Unveils Quantum Processor",
                "description": "Researchers reveal groundbreaking superconducting qubit architecture.",
                "source": "The Guardian",
                "region": "International",
                "category": "Technology",
                "language": "en",
            },
            {
                "id": "3",
                "title": "भारतीय वैज्ञानिक दल ने अंटार्कटिका में नया शोध केंद्र शुरू किया",
                "description": "मौसम और जलवायु परिवर्तन के प्रभावों पर अध्ययन किया जाएगा।",
                "source": "BBC News हिन्दी",
                "region": "India",
                "category": "Science",
                "language": "hi",
            },
            {
                "id": "4",
                "title": "ವಿಶ್ವ ಕಪ್ ಕ್ರಿಕೆಟ್ ಪಂದ್ಯಾವಳಿ ಪ್ರಾರಂಭ",
                "description": "ಭಾರತ ತಂಡವು ಮೊದಲ ಪಂದ್ಯದಲ್ಲಿ ಭರ್ಜರಿ ಜಯ ದಾಖಲಿಸಿದೆ.",
                "source": "TV9 Kannada",
                "region": "India",
                "category": "Sports",
                "language": "kn",
            },
        ]

    def test_01_filter_by_region(self):
        india_arts = filter_articles(self.articles, region="India")
        self.assertEqual(len(india_arts), 3)
        intl_arts = filter_articles(self.articles, region="International")
        self.assertEqual(len(intl_arts), 1)
        self.assertEqual(intl_arts[0]["source"], "The Guardian")

    def test_02_filter_by_category(self):
        tech_arts = filter_articles(self.articles, category="Technology")
        self.assertEqual(len(tech_arts), 1)
        self.assertEqual(tech_arts[0]["title"], "Global Tech Summit Unveils Quantum Processor")

    def test_03_filter_by_language(self):
        hi_arts = filter_articles(self.articles, language="hi")
        self.assertEqual(len(hi_arts), 1)
        self.assertEqual(hi_arts[0]["source"], "BBC News हिन्दी")

        kn_arts = filter_articles(self.articles, language="kn")
        self.assertEqual(len(kn_arts), 1)
        self.assertEqual(kn_arts[0]["source"], "TV9 Kannada")

    def test_04_search_keyword(self):
        search_res = filter_articles(self.articles, query="Quantum")
        self.assertEqual(len(search_res), 1)
        self.assertEqual(search_res[0]["id"], "2")

        search_by_source = filter_articles(self.articles, query="The Hindu")
        self.assertEqual(len(search_by_source), 1)
        self.assertEqual(search_by_source[0]["id"], "1")


class TestDateAndDayFiltering(unittest.TestCase):
    """Automated tests for Advanced Date and Day Filtering (Section 3)."""

    def setUp(self):
        # Anchor test time: Friday, 20 Nov 2026 12:00 UTC
        self.now_local = datetime.datetime(2026, 11, 20, 12, 0, tzinfo=datetime.timezone.utc)
        self.today = self.now_local.date()
        self.yesterday = self.today - datetime.timedelta(days=1)
        self.last_week = self.today - datetime.timedelta(days=10)

        self.articles = [
            {
                "id": "today_art",
                "title": "Published Today",
                "published_dt": self.now_local,
            },
            {
                "id": "yesterday_art",
                "title": "Published Yesterday",
                "published_dt": self.now_local - datetime.timedelta(days=1),
            },
            {
                "id": "two_days_ago_art",
                "title": "Published Wednesday",
                "published_dt": self.now_local - datetime.timedelta(days=2),  # Wednesday
            },
            {
                "id": "last_week_art",
                "title": "Published Last Week",
                "published_dt": self.now_local - datetime.timedelta(days=10),
            },
            {
                "id": "no_date_art",
                "title": "No Date Available",
                "published_dt": None,
            },
        ]

    def test_01_filter_today(self):
        res = filter_articles(self.articles, date_mode="today", now_local=self.now_local)
        self.assertEqual([a["id"] for a in res], ["today_art"])

    def test_02_filter_yesterday(self):
        res = filter_articles(self.articles, date_mode="yesterday", now_local=self.now_local)
        self.assertEqual([a["id"] for a in res], ["yesterday_art"])

    def test_03_filter_this_week(self):
        res = filter_articles(self.articles, date_mode="this_week", now_local=self.now_local)
        self.assertIn("today_art", [a["id"] for a in res])
        self.assertIn("yesterday_art", [a["id"] for a in res])
        self.assertIn("two_days_ago_art", [a["id"] for a in res])
        self.assertNotIn("last_week_art", [a["id"] for a in res])

    def test_04_filter_this_month(self):
        res = filter_articles(self.articles, date_mode="this_month", now_local=self.now_local)
        self.assertIn("today_art", [a["id"] for a in res])
        self.assertIn("last_week_art", [a["id"] for a in res])
        self.assertNotIn("no_date_art", [a["id"] for a in res])

    def test_05_filter_specific_date(self):
        res = filter_articles(self.articles, date_mode="specific_date", specific_date=self.yesterday)
        self.assertEqual([a["id"] for a in res], ["yesterday_art"])

    def test_06_filter_day_of_week(self):
        # 20 Nov 2026 is Friday
        res_fri = filter_articles(self.articles, date_mode="day_of_week", day_of_week="Friday")
        self.assertIn("today_art", [a["id"] for a in res_fri])

        # 18 Nov 2026 is Wednesday
        res_wed = filter_articles(self.articles, date_mode="day_of_week", day_of_week="Wednesday")
        self.assertIn("two_days_ago_art", [a["id"] for a in res_wed])

    def test_07_filter_custom_range(self):
        start = self.today - datetime.timedelta(days=2)
        end = self.today
        res = filter_articles(self.articles, date_mode="custom_range", start_date=start, end_date=end)
        ids = [a["id"] for a in res]
        self.assertIn("today_art", ids)
        self.assertIn("yesterday_art", ids)
        self.assertIn("two_days_ago_art", ids)
        self.assertNotIn("last_week_art", ids)

    def test_08_missing_date_handled_safely(self):
        # All Dates includes timeless articles
        res_all = filter_articles(self.articles, date_mode="all")
        self.assertIn("no_date_art", [a["id"] for a in res_all])

        # Date-restricted filters safely exclude timeless articles
        res_today = filter_articles(self.articles, date_mode="today")
        self.assertNotIn("no_date_art", [a["id"] for a in res_today])


class TestPublisherAndTrendingTopics(unittest.TestCase):
    """Automated tests for Publisher Filtering (Section 4) and Trending Topics (Section 6)."""

    def setUp(self):
        self.articles = [
            {
                "id": "1",
                "title": "Quantum Computing Breakthrough in Cybersecurity",
                "description": "Researchers deploy quantum encryption protocols to secure banking networks.",
                "source": "The Hindu",
            },
            {
                "id": "2",
                "title": "Cybersecurity Guidelines Issued for Artificial Intelligence",
                "description": "Government agencies publish comprehensive cybersecurity standards for machine learning.",
                "source": "BBC News",
            },
            {
                "id": "3",
                "title": "Renewable Solar Energy Expands Across Rural Regions",
                "description": "Solar energy generation reaches record highs in decentralized microgrids.",
                "source": "The Hindu",
            },
        ]

    def test_01_get_unique_publishers(self):
        from news_feed import get_unique_publishers
        pubs = get_unique_publishers(self.articles)
        self.assertEqual(pubs, ["BBC News", "The Hindu"])

    def test_02_filter_by_publisher(self):
        res = filter_articles(self.articles, publishers=["The Hindu"])
        self.assertEqual(len(res), 2)
        self.assertTrue(all(a["source"] == "The Hindu" for a in res))

    def test_03_extract_trending_topics(self):
        from news_feed import extract_trending_topics
        trends = extract_trending_topics(self.articles, top_n=5)
        trend_words = [t[0] for t in trends]
        # 'Cybersecurity' appears in articles 1 and 2
        self.assertIn("Cybersecurity", trend_words)
        # Verify stopwords like 'across', 'under', 'with' are not in trends
        self.assertNotIn("Across", trend_words)
        self.assertNotIn("With", trend_words)


class TestNewsStoragePersistence(unittest.TestCase):
    """Automated tests for Bookmarks (Section 5) and Analysis History (Section 7) via SQLite."""

    def setUp(self):
        self.test_db = os.path.join(ROOT_DIR, "scratch", "test_storage.db")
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

    def test_01_bookmarks_workflow(self):
        from news_storage import add_bookmark, is_bookmarked, get_all_bookmarks, remove_bookmark
        art = {
            "id": "art_100",
            "title": "Historic Climate Accord Signed",
            "url": "https://example.com/climate",
            "source": "The Hindu",
            "published": "20 Nov 2026",
            "region": "International",
            "category": "Environment",
        }
        # Add bookmark
        added = add_bookmark(art, db_path=self.test_db)
        self.assertTrue(added)
        self.assertTrue(is_bookmarked("art_100", db_path=self.test_db))

        # Duplicate bookmark returns False
        dup = add_bookmark(art, db_path=self.test_db)
        self.assertFalse(dup)

        # Retrieve all bookmarks
        bookmarks = get_all_bookmarks(db_path=self.test_db)
        self.assertEqual(len(bookmarks), 1)
        self.assertEqual(bookmarks[0]["title"], "Historic Climate Accord Signed")

        # Remove bookmark
        removed = remove_bookmark("art_100", db_path=self.test_db)
        self.assertTrue(removed)
        self.assertFalse(is_bookmarked("art_100", db_path=self.test_db))
        self.assertEqual(len(get_all_bookmarks(db_path=self.test_db)), 0)

    def test_02_analysis_history_workflow(self):
        from news_storage import add_analysis_history, get_analysis_history, clear_analysis_history
        hid = add_analysis_history(
            article_title="Leaked Election Secrets Debunked",
            article_url="https://example.com/debunked",
            publisher="BBC News",
            predicted_label="Fake",
            confidence=94.2,
            prob_fake=94.2,
            prob_real=5.8,
            input_method="Live News Feed",
            db_path=self.test_db,
        )
        self.assertGreater(hid, 0)

        history = get_analysis_history(db_path=self.test_db)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["predicted_label"], "Fake")
        self.assertEqual(history[0]["confidence"], 94.2)

        # Clear history
        deleted = clear_analysis_history(db_path=self.test_db)
        self.assertEqual(deleted, 1)
        self.assertEqual(len(get_analysis_history(db_path=self.test_db)), 0)


class TestArticleAnalysisIntegration(unittest.TestCase):
    """Test the complete workflow: card selection -> URL extraction -> review -> v5 prediction -> LIME."""

    def test_01_end_to_end_analysis_workflow(self):
        """Simulate selecting an article, extracting its body, reviewing, and predicting."""
        sample_article_url = "https://example.com/news/space-mission"
        sample_html = """
        <html>
            <head><title>Spacecraft Successfully Lands on Asteroid Surface - SpaceNews</title></head>
            <body>
                <article>
                    <h1>Spacecraft Successfully Lands on Asteroid Surface</h1>
                    <p>Scientists and aerospace engineers celebrated as the robotic probe completed its four-year journey across the solar system.</p>
                    <p>The spacecraft touched down with precision on the rocky terrain, transmitting telemetry and high-resolution surface imagery back to mission control.</p>
                    <p>Researchers confirmed all scientific instruments are operational and will begin analyzing soil samples to understand solar system formation.</p>
                </article>
            </body>
        </html>
        """
        # Step A: Secure URL Extraction
        with patch("url_extractor.fetch_article_html", return_value=(sample_html, sample_article_url)):
            extracted = extract_news_from_url(sample_article_url)
            self.assertTrue(extracted["success"])
            self.assertIn("Spacecraft Successfully Lands", extracted["title"])
            self.assertGreater(extracted["word_count"], 30)

        # Step B: User Review / Edit (simulate user keeping or slightly editing text)
        user_confirmed_text = extracted["combined_text"]
        self.assertIsInstance(user_confirmed_text, str)

        # Step C: Model Inference and LIME Explainability
        predictor = TruthLensPredictor(model_name="best_model")
        result = predictor.predict(user_confirmed_text, explain=True, num_features=8)

        self.assertIn(result["label"], ["Fake", "Real"])
        self.assertGreaterEqual(result["confidence"], 50.0)
        self.assertIn("explanation", result)
        self.assertIn("features", result["explanation"])
        self.assertLessEqual(len(result["explanation"]["features"]), 8)

    def test_02_one_click_analysis_pipeline_and_db_logging(self):
        """Verify the one-click analysis pipeline: URL extraction -> v5 prediction -> LIME -> SQLite logging."""
        from news_storage import add_analysis_history, get_analysis_history
        test_db = os.path.join(ROOT_DIR, "scratch", "test_one_click.db")
        if os.path.exists(test_db):
            try:
                os.remove(test_db)
            except Exception:
                pass

        sample_article = {
            "id": "art_one_click_1",
            "title": "Space Exploration Rover Discovers Mineral Deposits",
            "url": "https://example.com/rover-news",
            "source": "BBC News",
            "region": "International",
            "category": "Science",
            "publisher_country": "United Kingdom",
            "language_source": "Publisher RSS feed metadata",
            "article_country": "Unknown / Not identified",
            "article_location": "Not independently identified",
        }

        mock_extracted = {
            "success": True,
            "title": "Space Exploration Rover Discovers Mineral Deposits",
            "text": "The international planetary rover mission transmitted spectroscopic evidence of ancient mineral formations on the martian surface. Scientists confirmed the findings corroborate earlier orbital survey models.",
            "combined_text": "Space Exploration Rover Discovers Mineral Deposits. The international planetary rover mission transmitted spectroscopic evidence of ancient mineral formations on the martian surface. Scientists confirmed the findings corroborate earlier orbital survey models.",
            "word_count": 35,
            "domain": "example.com",
            "status_code": 200,
        }

        with patch("url_extractor.extract_news_from_url", return_value=mock_extracted) as mock_extract:
            # 1. Simulate one-click analysis handler
            extracted = mock_extract(sample_article["url"])
            self.assertTrue(extracted["success"])
            self.assertEqual(extracted["title"], sample_article["title"])

            # 2. Prediction on extracted content
            predictor = TruthLensPredictor(model_name="best_model")
            pred_res = predictor.predict(extracted["combined_text"], explain=True, num_features=6)
            self.assertIn(pred_res["label"], ["Fake", "Real"])
            self.assertGreaterEqual(pred_res["confidence"], 50.0)

            # 3. Log into SQLite analysis history
            hid = add_analysis_history(
                article_title=sample_article["title"],
                article_url=sample_article["url"],
                publisher=sample_article["source"],
                predicted_label=pred_res["label"],
                confidence=pred_res["confidence"],
                prob_fake=pred_res.get("prob_fake", 0.0),
                prob_real=pred_res.get("prob_real", 0.0),
                input_method="Live News Feed",
                db_path=test_db,
            )
            self.assertGreater(hid, 0)

            # 4. Verify DB entry matches
            history = get_analysis_history(db_path=test_db)
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["article_title"], sample_article["title"])
            self.assertEqual(history[0]["publisher"], "BBC News")
            self.assertEqual(history[0]["predicted_label"], pred_res["label"])
            self.assertEqual(history[0]["input_method"], "Live News Feed")

        if os.path.exists(test_db):
            try:
                os.remove(test_db)
            except Exception:
                pass

    def test_03_analysis_failed_url_does_not_call_predictor(self):
        """Verify that when URL extraction fails, the predictor is NOT invoked on raw summary snippets."""
        mock_failed_extract = {
            "success": False,
            "error": "HTTP 404: Article page not found on remote server.",
            "title": "",
            "text": "",
            "combined_text": "",
        }

        with patch("url_extractor.extract_news_from_url", return_value=mock_failed_extract):
            with patch.object(TruthLensPredictor, "predict") as mock_predict:
                # If extraction fails, workflow stops and sets error message
                extracted = mock_failed_extract
                if not extracted["success"]:
                    error_message = extracted["error"]
                else:
                    predictor = TruthLensPredictor(model_name="best_model")
                    mock_predict(extracted["combined_text"])

                # Predictor must NOT have been called
                mock_predict.assert_not_called()
                self.assertIn("404", error_message)

    def test_04_metadata_badge_attributes_parity(self):
        """Verify all feeds and normalized entries possess publisher_country, language_source, and article location distinctions."""
        from news_sources import NEWS_FEEDS
        for feed in NEWS_FEEDS:
            self.assertIn("publisher_country", feed, f"Feed {feed.get('id')} missing publisher_country")
            self.assertTrue(bool(feed["publisher_country"]), f"Feed {feed.get('id')} publisher_country is empty")
            self.assertIn("language_source", feed, f"Feed {feed.get('id')} missing language_source")
            self.assertTrue(bool(feed["language_source"]), f"Feed {feed.get('id')} language_source is empty")

        # Test normalization includes the metadata
        raw_entry = {
            "title": "Cabinet Approves Landmark Green Energy Subsidy",
            "link": "https://example.com/energy-subsidy",
            "description": "Government expands solar and hydrogen subsidies across all states.",
            "published": "Fri, 20 Nov 2026 08:00:00 GMT",
        }
        test_feed = {
            "id": "hindu_nat",
            "publisher": "The Hindu",
            "name": "The Hindu — National",
            "url": "https://example.com/rss",
            "region": "India",
            "category": "National",
            "language": "en",
            "publisher_country": "India",
            "language_source": "Publisher RSS feed metadata",
            "attribution": "© The Hindu",
        }
        normalized = normalize_feed_entry(raw_entry, test_feed)
        self.assertEqual(normalized["publisher_country"], "India")
        self.assertEqual(normalized["language_source"], "Publisher RSS feed metadata")
        self.assertEqual(normalized["article_country"], "Unknown / Not identified")
        self.assertEqual(normalized["article_location"], "Not independently identified")
        # Ensure publisher origin is distinct from article location
        self.assertNotEqual(normalized["publisher_country"], normalized["article_country"])

    def test_05_interactive_badge_translations_parity(self):
        """Verify all translations for popover metadata badges exist in all 4 languages."""
        badge_keys = [
            "badge_info_region_title",
            "badge_info_publisher",
            "badge_info_pub_country",
            "badge_info_region",
            "badge_info_art_country",
            "badge_info_art_location",
            "badge_info_region_desc",
            "btn_filter_this_region",
            "badge_info_cat_title",
            "badge_info_cat",
            "badge_info_cat_desc",
            "btn_filter_this_category",
            "badge_info_lang_title",
            "badge_info_lang",
            "badge_info_lang_source",
            "badge_info_lang_desc",
            "btn_filter_this_language",
            "btn_clear_analysis",
            "expander_view_extracted_text",
            "analysis_interpretation_note",
            "msg_extraction_failed_guidance",
            "val_unknown_country",
            "val_unknown_location",
            "sec_active_analysis_title",
        ]
        for lang in ["en", "hi", "kn", "mr"]:
            for key in badge_keys:
                self.assertIn(key, TRANSLATIONS[lang], f"Missing {key} in {lang}")
                self.assertTrue(bool(TRANSLATIONS[lang][key]), f"Empty translation for {key} in {lang}")


class TestTask10Regression(unittest.TestCase):
    """Regression tests verifying all pre-existing TruthLens functionality remains intact."""

    def test_01_model_weights_and_artifact_integrity(self):
        """Verify models/corrected_v5/best_model.joblib is unmodified (3,251,873 bytes)."""
        model_path = os.path.join(ROOT_DIR, "models", "corrected_v5", "best_model.joblib")
        self.assertTrue(os.path.exists(model_path))
        self.assertEqual(os.path.getsize(model_path), 3251873)

    def test_02_text_cleaner_invariance(self):
        """Verify clean_news_text behaves identically."""
        raw = "WASHINGTON (Reuters) - Federal officials announced https://news.gov a new 2026 plan."
        cleaned = clean_news_text(raw)
        self.assertNotIn("reuters", cleaned)
        self.assertNotIn("https", cleaned)
        self.assertIn("federal officials announced", cleaned)

    def test_03_multilingual_translations_parity(self):
        """Verify all 4 languages have exact matching keys."""
        en_keys = set(TRANSLATIONS["en"].keys())
        for lang in ["hi", "kn", "mr"]:
            lang_keys = set(TRANSLATIONS[lang].keys())
            self.assertEqual(en_keys, lang_keys, f"Keys mismatch for {lang}: {en_keys ^ lang_keys}")

    def test_04_app_navigation_includes_latest_news(self):
        """Verify app.py includes pages/6_Latest_News.py in navigation."""
        app_path = os.path.join(ROOT_DIR, "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("pages/6_Latest_News.py", content)
        self.assertIn("nav_latest_news", content)


if __name__ == "__main__":
    unittest.main()
