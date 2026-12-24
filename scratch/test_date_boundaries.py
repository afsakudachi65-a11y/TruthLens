import datetime
import zoneinfo
import unittest

INDIA_TZ = zoneinfo.ZoneInfo("Asia/Kolkata")

class TestIndiaDateBoundaries(unittest.TestCase):
    def test_utc_midnight_transition(self):
        # 19:00 UTC on Nov 19 is 00:30 IST on Nov 20 (Today in India)
        dt_utc = datetime.datetime(2026, 11, 19, 19, 0, tzinfo=datetime.timezone.utc)
        dt_ist = dt_utc.astimezone(INDIA_TZ)
        self.assertEqual(dt_ist.date(), datetime.date(2026, 11, 20))

        # 18:29 UTC on Nov 19 is 23:59 IST on Nov 19 (Yesterday in India)
        dt_utc_yest = datetime.datetime(2026, 11, 19, 18, 29, tzinfo=datetime.timezone.utc)
        dt_ist_yest = dt_utc_yest.astimezone(INDIA_TZ)
        self.assertEqual(dt_ist_yest.date(), datetime.date(2026, 11, 19))

    def test_yesterday_excludes_today(self):
        today_ist = datetime.date(2026, 11, 20)
        yesterday_ist = today_ist - datetime.timedelta(days=1)

        art_today = datetime.datetime(2026, 11, 20, 10, 0, tzinfo=INDIA_TZ)
        art_yesterday = datetime.datetime(2026, 11, 19, 15, 0, tzinfo=INDIA_TZ)
        art_two_days_ago = datetime.datetime(2026, 11, 18, 12, 0, tzinfo=INDIA_TZ)

        # Check filter
        self.assertFalse(art_today.date() == yesterday_ist)
        self.assertTrue(art_yesterday.date() == yesterday_ist)
        self.assertFalse(art_two_days_ago.date() == yesterday_ist)

if __name__ == "__main__":
    unittest.main()
