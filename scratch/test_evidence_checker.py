"""Comprehensive unit tests for Real News Discovery & Evidence-Based Verification."""

import os
import sys
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import evidence_checker as ec
from translations import TRANSLATIONS


def _mk_art(
    pub: str,
    url: str,
    headline: str,
    body: str,
    tier: str = "established_independent",
    content_source: str = "full_article",
    cluster: int = 1,
    syndicated: bool = False,
):
    tier_lbl = {
        "official_primary": "Official / Primary Source",
        "fact_checker": "Fact-Checking Organization",
        "established_independent": "Established News Publisher",
        "web_news": "Indexed News Source",
    }[tier]
    return {
        "headline": headline,
        "publisher": pub,
        "published": "20 Dec 2026",
        "url": url,
        "canonical_url": url,
        "publisher_domain": ec._extract_domain(url),
        "snippet": body[:160],
        "extracted_body": body if content_source == "full_article" else "",
        "content_source": content_source,
        "source_tier": tier,
        "source_tier_label": tier_lbl,
        "syndication_cluster": cluster,
        "is_syndicated_duplicate": syndicated,
        "evidence_summary": body[:200],
        "relevance_score": 5.0,
    }


class TestEvidenceChecker(unittest.TestCase):
    def setUp(self):
        ec.clear_evidence_cache()

    def test_01_claim_extraction_across_five_domains(self):
        # 1. Entertainment winner claim
        ent = ec.extract_claim_profile("Person X has won Bigg Boss.")
        self.assertEqual(ent["intent"], "winner_announcement")
        self.assertEqual(ent["claimed_subject"], "Person X")
        self.assertEqual(ent["claimed_event"], "Bigg Boss")
        self.assertIn("Bigg Boss", ent["entities"])
        self.assertTrue(any("winner" in q.lower() for q in ent["queries"]))

        # 2. Politics / Governance
        pol = ec.extract_claim_profile("Parliament passed the new digital privacy bill in New Delhi on Monday.")
        self.assertIn("New Delhi", pol["entities"])
        self.assertTrue(len(pol["queries"]) >= 1)

        # 3. Sports
        sp = ec.extract_claim_profile("India defeated Australia in the Perth Test cricket match.")
        self.assertIn("India", sp["entities"])
        self.assertIn("Australia", sp["entities"])

        # 4. Science
        sci = ec.extract_claim_profile("ISRO launched the SPADEX satellite mission from Sriharikota in December 2026.")
        self.assertEqual(sci["intent"], "official_statement")
        self.assertIn("ISRO", sci["entities"])
        self.assertIn("2026", sci["dates_and_numbers"])

        # 5. International
        intl = ec.extract_claim_profile("United Nations released a global climate report in Geneva.")
        self.assertIn("United Nations", intl["entities"])
        self.assertIn("Geneva", intl["entities"])

    def test_02_conflicting_winner_detection_bigg_boss(self):
        profile = ec.extract_claim_profile("Person X has won Bigg Boss.")
        payload = {
            "articles": [
                _mk_art(
                    "The Indian Express",
                    "https://indianexpress.com/article/bb20",
                    "Bigg Boss 20 Winner LIVE Updates: Yung DSA lifts trophy",
                    "After months inside the house, Yung DSA is declared the winner of Bigg Boss 20 on Sunday.",
                    tier="established_independent",
                    cluster=1,
                ),
                _mk_art(
                    "Alt News",
                    "https://www.altnews.in/bigg-boss-viral-hoax",
                    "Fact check: Viral post falsely claiming wrong Bigg Boss finale result is fake",
                    "Social media posts circulating fabricated winner graphics for Bigg Boss are false and misleading.",
                    tier="fact_checker",
                    cluster=2,
                ),
            ]
        }
        comp = ec.analyze_claim_vs_evidence(profile, payload)
        self.assertEqual(comp["status"], ec.STATUS_CONFLICTING)
        self.assertTrue(len(comp["contradictory_details"]) >= 1)
        self.assertTrue(any("Person X" in c or "debunked" in c for c in comp["contradictory_details"]))

    def test_03_unannounced_winner_does_not_fabricate(self):
        profile = ec.extract_claim_profile("Person X has won Bigg Boss.")
        payload = {
            "articles": [
                _mk_art(
                    "NDTV",
                    "https://www.ndtv.com/entertainment/bb-finale-preview",
                    "Bigg Boss Finale Preview: Top finalists await grand finale results",
                    "The Bigg Boss finale is set to crown its winner next week ahead of finale voting.",
                    tier="established_independent",
                    cluster=1,
                )
            ]
        }
        comp = ec.analyze_claim_vs_evidence(profile, payload)
        self.assertEqual(comp["status"], ec.STATUS_INSUFFICIENT)
        self.assertEqual(comp["confirmed_details"], ["Sources confirm the event (Bigg Boss) exists in recent news coverage."])
        self.assertTrue(any("does not establish" in u for u in comp["unknown_details"]))

    def test_04_syndicated_copies_not_counted_as_multiple_independent(self):
        profile = ec.extract_claim_profile("ISRO launched PSLV satellite mission from Sriharikota.")
        arts = [
            _mk_art(
                "The Hindu",
                "https://www.thehindu.com/sci-tech/isro-pslv",
                "ISRO successfully launches PSLV satellite mission from Sriharikota",
                "ISRO successfully launched the PSLV satellite mission from Sriharikota today.",
                tier="established_independent",
                cluster=1,
            ),
            _mk_art(
                "Deccan Herald",
                "https://www.deccanherald.com/sci-tech/isro-pslv",
                "ISRO successfully launches PSLV satellite mission from Sriharikota",
                "ISRO successfully launched the PSLV satellite mission from Sriharikota today.",
                tier="established_independent",
                cluster=2,
            ),
        ]
        clustered = ec._mark_syndication_clusters(arts)
        self.assertEqual(clustered[0]["syndication_cluster"], clustered[1]["syndication_cluster"])
        self.assertTrue(clustered[1]["is_syndicated_duplicate"])

        comp = ec.analyze_claim_vs_evidence(profile, {"articles": clustered})
        # Only 1 unique cluster -> cannot claim Multiple Independent Sources Support
        self.assertEqual(comp["status"], ec.STATUS_INSUFFICIENT)
        self.assertEqual(comp["independent_source_count"], 1)

    def test_05_multiple_independent_and_official_statuses(self):
        profile = ec.extract_claim_profile("ISRO launched PSLV satellite mission from Sriharikota.")
        # Two distinct non-syndicated reputable outlets
        payload_multi = {
            "articles": [
                _mk_art(
                    "The Hindu",
                    "https://www.thehindu.com/sci-tech/isro-1",
                    "ISRO places PSLV mission satellite cleanly in polar orbit",
                    "Engineers at ISRO confirmed that the PSLV satellite mission launched from Sriharikota reached orbit cleanly.",
                    tier="established_independent",
                    cluster=1,
                ),
                _mk_art(
                    "BBC News",
                    "https://www.bbc.com/news/science-environment-isro-2",
                    "India's space agency achieves new Sriharikota launch milestone",
                    "Scientists observed India's ISRO PSLV satellite mission lifting off from Sriharikota spaceport.",
                    tier="established_independent",
                    cluster=2,
                ),
            ]
        }
        comp_multi = ec.analyze_claim_vs_evidence(profile, payload_multi)
        self.assertEqual(comp_multi["status"], ec.STATUS_MULTIPLE_SUPPORT)

        # Official primary source found
        payload_official = {
            "articles": [
                _mk_art(
                    "PIB India",
                    "https://pib.gov.in/PressRelease.aspx?PRID=123",
                    "ISRO PSLV satellite mission official press release",
                    "ISRO successfully launched the PSLV satellite mission from Sriharikota under Department of Space oversight.",
                    tier="official_primary",
                    cluster=1,
                )
            ]
        }
        comp_off = ec.analyze_claim_vs_evidence(profile, payload_official)
        self.assertEqual(comp_off["status"], ec.STATUS_OFFICIAL_FOUND)

    def test_06_no_matching_reports_and_url_security(self):
        profile = ec.extract_claim_profile("Unverifiable fabricated event xyzzy 999.")
        comp = ec.analyze_claim_vs_evidence(profile, {"articles": []})
        self.assertEqual(comp["status"], ec.STATUS_NO_REPORTS)

        bing_url = "http://www.bing.com/news/apiclick.aspx?ref=FexRss&url=https%3a%2f%2fwww.thehindu.com%2fnews%2ftest"
        self.assertEqual(ec.unwrap_search_redirect_url(bing_url), "https://www.thehindu.com/news/test")
        # SSRF fetch must reject private/loopback URL cleanly without crashing
        self.assertEqual(ec._fetch_search_rss("http://127.0.0.1/feed.xml", "Bad"), [])
        self.assertEqual(ec._fetch_search_rss("http://169.254.169.254/latest", "Bad"), [])

    def test_07_translations_parity_for_evidence_keys(self):
        ev_keys = [k for k in TRANSLATIONS["en"] if k.startswith("ev_")]
        self.assertGreaterEqual(len(ev_keys), 25)
        for lang in ("hi", "kn", "mr"):
            for k in ev_keys:
                self.assertIn(k, TRANSLATIONS[lang])
                self.assertTrue(TRANSLATIONS[lang][k].strip())


if __name__ == "__main__":
    unittest.main(verbosity=2)
