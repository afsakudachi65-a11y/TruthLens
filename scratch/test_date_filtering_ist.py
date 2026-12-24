"""
scratch/test_date_filtering_ist.py
==================================
Comprehensive test suite verifying Asia/Kolkata (IST) date filtering across all 7 modes:
1. Today
2. Yesterday (strictly excludes today and earlier dates)
3. This Week
4. This Month
5. Specific Date
6. Day of Week
7. Custom Range
8. Missing / invalid publication dates
9. Timezone boundary conversions (UTC midnight transitions to IST)
"""

import datetime
import os
import sys
import unittest
import zoneinfo

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from news_feed import INDIA_TZ, filter_articles, get_article_india_date, matches_date_filter


class TestDateFilteringIST(unittest.TestCase):
    def setUp(self):
        # Anchor IST reference point: Friday, 20 Nov 2026 12:00:00 IST
        self.ref_now_ist = datetime.datetime(2026, 11, 20, 12, 0, 0, tzinfo=INDIA_TZ)
        self.today_ist = self.ref_now_ist.date()  # 2026-11-20
        self.yesterday_ist = self.today_ist - datetime.timedelta(days=1)  # 2026-11-19

        # Articles with various timestamps
        self.articles = [
            # 1. Published today in IST (20 Nov 2026 10:00 IST)
            {
                "id": "art_today_ist",
                "title": "Today's Article IST",
                "published_dt": datetime.datetime(2026, 11, 20, 10, 0, 0, tzinfo=INDIA_TZ),
            },
            # 2. Published at 19:00 UTC on Nov 19 -> 00:30 IST on Nov 20 (MUST BE TODAY IN IST!)
            {
                "id": "art_utc_boundary_today",
                "title": "UTC Late Night is Today in IST",
                "published_dt": datetime.datetime(2026, 11, 19, 19, 0, 0, tzinfo=datetime.timezone.utc),
            },
            # 3. Published yesterday in IST (19 Nov 2026 15:00 IST)
            {
                "id": "art_yesterday_ist",
                "title": "Yesterday Article IST",
                "published_dt": datetime.datetime(2026, 11, 19, 15, 0, 0, tzinfo=INDIA_TZ),
            },
            # 4. Published at 18:00 UTC on Nov 19 -> 23:30 IST on Nov 19 (MUST BE YESTERDAY IN IST!)
            {
                "id": "art_utc_boundary_yesterday",
                "title": "UTC Evening is Yesterday in IST",
                "published_dt": datetime.datetime(2026, 11, 19, 18, 0, 0, tzinfo=datetime.timezone.utc),
            },
            # 5. Published Wednesday in IST (18 Nov 2026 14:00 IST)
            {
                "id": "art_wednesday",
                "title": "Wednesday Story IST",
                "published_dt": datetime.datetime(2026, 11, 18, 14, 0, 0, tzinfo=INDIA_TZ),
            },
            # 6. Published earlier this month (05 Nov 2026 10:00 IST)
            {
                "id": "art_this_month",
                "title": "Earlier this month",
                "published_dt": datetime.datetime(2026, 11, 5, 10, 0, 0, tzinfo=INDIA_TZ),
            },
            # 7. Published last month (25 Oct 2026 10:00 IST)
            {
                "id": "art_last_month",
                "title": "Last month story",
                "published_dt": datetime.datetime(2026, 10, 25, 10, 0, 0, tzinfo=INDIA_TZ),
            },
            # 8. Missing publication date
            {
                "id": "art_no_date",
                "title": "Article without date",
                "published_dt": None,
            },
        ]

    def test_01_today_filter_strictly_today_ist(self):
        """Today filter includes only articles from today in IST (20 Nov 2026)."""
        res = filter_articles(self.articles, date_mode="today", now_local=self.ref_now_ist)
        ids = [a["id"] for a in res]
        self.assertIn("art_today_ist", ids)
        self.assertIn("art_utc_boundary_today", ids)  # 19:00 UTC Nov 19 is 00:30 IST Nov 20
        self.assertNotIn("art_yesterday_ist", ids)
        self.assertNotIn("art_utc_boundary_yesterday", ids)
        self.assertNotIn("art_wednesday", ids)
        self.assertNotIn("art_no_date", ids)

    def test_02_yesterday_filter_strictly_yesterday_ist(self):
        """Yesterday filter includes strictly articles from yesterday in IST (19 Nov 2026) and EXCLUDES today."""
        res = filter_articles(self.articles, date_mode="yesterday", now_local=self.ref_now_ist)
        ids = [a["id"] for a in res]
        # Must include yesterday's IST articles
        self.assertIn("art_yesterday_ist", ids)
        self.assertIn("art_utc_boundary_yesterday", ids)  # 18:00 UTC Nov 19 is 23:30 IST Nov 19
        # Must STRICTLY EXCLUDE today's articles
        self.assertNotIn("art_today_ist", ids)
        self.assertNotIn("art_utc_boundary_today", ids)
        # Must exclude other days
        self.assertNotIn("art_wednesday", ids)
        self.assertNotIn("art_this_month", ids)
        self.assertNotIn("art_no_date", ids)

    def test_03_this_week_filter(self):
        """This Week includes current ISO week in IST (Monday 16 Nov to Sunday 22 Nov 2026)."""
        res = filter_articles(self.articles, date_mode="this_week", now_local=self.ref_now_ist)
        ids = [a["id"] for a in res]
        self.assertIn("art_today_ist", ids)
        self.assertIn("art_yesterday_ist", ids)
        self.assertIn("art_wednesday", ids)
        self.assertNotIn("art_this_month", ids)  # Nov 5 is in previous week
        self.assertNotIn("art_last_month", ids)
        self.assertNotIn("art_no_date", ids)

    def test_04_this_month_filter(self):
        """This Month includes November 2026 articles, excludes October 2026."""
        res = filter_articles(self.articles, date_mode="this_month", now_local=self.ref_now_ist)
        ids = [a["id"] for a in res]
        self.assertIn("art_today_ist", ids)
        self.assertIn("art_yesterday_ist", ids)
        self.assertIn("art_this_month", ids)
        self.assertNotIn("art_last_month", ids)
        self.assertNotIn("art_no_date", ids)

    def test_05_specific_date_filter(self):
        """Specific Date strictly matches only the chosen calendar date in IST."""
        # Query 19 Nov 2026
        target_date = datetime.date(2026, 11, 19)
        res = filter_articles(
            self.articles,
            date_mode="specific_date",
            specific_date=target_date,
            now_local=self.ref_now_ist,
        )
        ids = [a["id"] for a in res]
        self.assertEqual(sorted(ids), sorted(["art_yesterday_ist", "art_utc_boundary_yesterday"]))
        self.assertNotIn("art_today_ist", ids)
        self.assertNotIn("art_no_date", ids)

    def test_06_day_of_week_filter(self):
        """Day of Week matches weekday in IST (Friday=20 Nov, Wednesday=18 Nov)."""
        res_fri = filter_articles(
            self.articles,
            date_mode="day_of_week",
            day_of_week="Friday",
            now_local=self.ref_now_ist,
        )
        ids_fri = [a["id"] for a in res_fri]
        self.assertIn("art_today_ist", ids_fri)
        self.assertIn("art_utc_boundary_today", ids_fri)
        self.assertNotIn("art_yesterday_ist", ids_fri)

        res_wed = filter_articles(
            self.articles,
            date_mode="day_of_week",
            day_of_week="Wednesday",
            now_local=self.ref_now_ist,
        )
        ids_wed = [a["id"] for a in res_wed]
        self.assertIn("art_wednesday", ids_wed)
        self.assertNotIn("art_today_ist", ids_wed)

    def test_07_custom_range_filter(self):
        """Custom Range matches inclusive start and end dates in IST."""
        start = datetime.date(2026, 11, 18)
        end = datetime.date(2026, 11, 19)
        res = filter_articles(
            self.articles,
            date_mode="custom_range",
            start_date=start,
            end_date=end,
            now_local=self.ref_now_ist,
        )
        ids = [a["id"] for a in res]
        self.assertIn("art_wednesday", ids)
        self.assertIn("art_yesterday_ist", ids)
        self.assertIn("art_utc_boundary_yesterday", ids)
        self.assertNotIn("art_today_ist", ids)
        self.assertNotIn("art_this_month", ids)
        self.assertNotIn("art_no_date", ids)

    def test_08_missing_dates_handled_safely(self):
        """Missing dates appear in 'all' but never in date-restricted filters."""
        res_all = filter_articles(self.articles, date_mode="all")
        self.assertIn("art_no_date", [a["id"] for a in res_all])

        for mode in ["today", "yesterday", "this_week", "this_month"]:
            res_mode = filter_articles(self.articles, date_mode=mode, now_local=self.ref_now_ist)
            self.assertNotIn("art_no_date", [a["id"] for a in res_mode])


if __name__ == "__main__":
    unittest.main()
