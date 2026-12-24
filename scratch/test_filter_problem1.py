import datetime
import os
import sys
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from news_feed import filter_articles, matches_category, matches_date_filter
from news_sources import CATEGORIES, NEWS_FEEDS


class TestFilterProblem1(unittest.TestCase):
    def setUp(self):
        self.today = datetime.datetime.now().astimezone()
        self.yesterday = self.today - datetime.timedelta(days=1)
        self.two_days_ago = self.today - datetime.timedelta(days=2)

        self.mock_articles = [
            {
                "id": "1",
                "title": "India Wins Cricket Test Match by 5 Wickets",
                "description": "A thrilling day of cricket at the stadium.",
                "category": "Sports",
                "region": "India",
                "language": "en",
                "source": "NDTV",
                "published_dt": self.today,
            },
            {
                "id": "2",
                "title": "General Top Story: Government announces election schedule",
                "description": "The cabinet and election commission set poll dates for parliament.",
                "category": "National",
                "region": "India",
                "language": "en",
                "source": "Times of India",
                "published_dt": self.yesterday,
            },
            {
                "id": "3",
                "title": "Global Markets React to Inflation Rates",
                "description": "Stock indices saw sharp movement after central bank policy decisions.",
                "category": "Business",
                "region": "International",
                "language": "en",
                "source": "BBC News",
                "published_dt": self.two_days_ago,
            },
            {
                "id": "4",
                "title": "New Blockbuster Movie Hits Box Office Records",
                "description": "The film actor and director celebrated the weekend opening.",
                "category": "Entertainment",
                "region": "International",
                "language": "en",
                "source": "BBC News",
                "published_dt": self.today,
            },
            {
                "id": "5",
                "title": "Tech Giant Unveils Artificial Intelligence Breakthrough",
                "description": "New AI models improve semiconductor designs and software workflows.",
                "category": "Technology",
                "region": "International",
                "language": "en",
                "source": "The Guardian",
                "published_dt": self.today,
            },
        ]

    def test_all_12_categories_recognized(self):
        self.assertEqual(len(CATEGORIES), 12)
        for cat in CATEGORIES:
            # Filtering with each category should not crash
            res = filter_articles(self.mock_articles, category=cat)
            self.assertIsInstance(res, list)

    def test_sports_filtering(self):
        res = filter_articles(self.mock_articles, category="Sports")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["id"], "1")

    def test_keyword_fallback_on_general_feed(self):
        # Article 2 has category="National", but title mentions "election" and "parliament" -> matches Politics!
        res = filter_articles(self.mock_articles, category="Politics")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["id"], "2")

    def test_entertainment_filtering(self):
        res = filter_articles(self.mock_articles, category="Entertainment")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["id"], "4")

    def test_empty_category_never_falls_back(self):
        res = filter_articles(self.mock_articles, category="Health")
        self.assertEqual(len(res), 0)  # Empty list, never silent fallback to all

    def test_today_filtering(self):
        res = filter_articles(self.mock_articles, date_mode="today")
        ids = {r["id"] for r in res}
        self.assertEqual(ids, {"1", "4", "5"})

    def test_yesterday_strictly_yesterday(self):
        res = filter_articles(self.mock_articles, date_mode="yesterday")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["id"], "2")


if __name__ == "__main__":
    unittest.main()
