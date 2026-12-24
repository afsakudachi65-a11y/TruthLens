"""Unit tests for Complete Multilingual Live News Feed Translation."""

import os
import sys
import tempfile
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from news_storage import init_db
from translation_service import (
    clear_translation_cache,
    set_custom_translation_backend,
    translate_news_articles_batch,
    translate_news_content,
    translate_text,
    translate_topics_batch,
)


class TestMultilingualLiveNewsTranslation(unittest.TestCase):
    def setUp(self):
        clear_translation_cache()
        self.tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp_db.close()
        init_db(self.tmp_db.name)

    def tearDown(self):
        set_custom_translation_backend(None)
        clear_translation_cache()
        try:
            os.remove(self.tmp_db.name)
        except OSError:
            pass

    def test_01_english_bypass_preserves_original(self):
        calls = []

        def mock_tr(text, src, tgt):
            calls.append((text, src, tgt))
            return f"[{tgt}] {text}"

        set_custom_translation_backend(mock_tr)
        art = {
            "id": "art_en_1",
            "title": "Central Bank keeps policy rate steady",
            "description": "Inflation remains within target range.",
            "source": "The Hindu",
            "url": "https://example.com/1",
            "published": "20 Dec 2026",
            "language": "en",
        }
        out = translate_news_content(art, "en", db_path=self.tmp_db.name)
        self.assertEqual(len(calls), 0)
        self.assertEqual(out["translation_status"], "bypass")
        self.assertEqual(out["display_title"], art["title"])
        self.assertEqual(out["source"], "The Hindu")
        self.assertEqual(out["url"], "https://example.com/1")

    def test_02_hindi_kannada_marathi_translation_and_metadata_preservation(self):
        prefix = {"hi": "हिन्दी:", "kn": "ಕನ್ನಡ:", "mr": "मराठी:"}
        set_custom_translation_backend(lambda text, src, tgt: f"{prefix[tgt]} {text}")

        art = {
            "id": "art_ml_1",
            "title": "Parliament discusses clean energy bill",
            "description": "Lawmakers reviewed solar targets for 2030.",
            "source": "Indian Express",
            "url": "https://example.com/energy",
            "published": "20 Dec 2026, 09:00 PM IST",
            "language": "en",
        }

        for tgt in ("hi", "kn", "mr"):
            out = translate_news_content(art, tgt, db_path=self.tmp_db.name)
            self.assertEqual(out["translation_status"], "translated")
            self.assertTrue(out["display_title"].startswith(prefix[tgt]))
            self.assertTrue(out["display_description"].startswith(prefix[tgt]))
            # Original text and publisher metadata must stay unchanged
            self.assertEqual(out["original_title"], art["title"])
            self.assertEqual(out["original_description"], art["description"])
            self.assertEqual(out["source"], "Indian Express")
            self.assertEqual(out["url"], "https://example.com/energy")
            self.assertEqual(out["published"], "20 Dec 2026, 09:00 PM IST")

    def test_03_partial_failure_does_not_block_batch(self):
        def flaky_tr(text, src, tgt):
            if "FAIL_ME" in text:
                raise RuntimeError("Simulated provider timeout")
            return f"[{tgt}] {text}"

        set_custom_translation_backend(flaky_tr)
        articles = [
            {"id": "a1", "title": "Good headline", "description": "Valid summary", "language": "en", "source": "BBC", "url": "https://bbc.co.uk/1"},
            {"id": "a2", "title": "FAIL_ME headline", "description": "Broken summary", "language": "en", "source": "NDTV", "url": "https://ndtv.com/2"},
        ]
        res = translate_news_articles_batch(articles, "kn", db_path=self.tmp_db.name)
        self.assertEqual(len(res), 2)
        self.assertEqual(res[0]["translation_status"], "translated")
        self.assertEqual(res[0]["display_title"], "[kn] Good headline")
        self.assertEqual(res[1]["translation_status"], "unavailable")
        self.assertEqual(res[1]["display_title"], "FAIL_ME headline")

    def test_04_sqlite_and_memory_cache_avoid_repeat_calls(self):
        from news_storage import save_cached_news_translation
        from translation_service import _build_news_cache_key

        raw_txt = "Supreme Court delivers key verdict today"
        ckey, thash = _build_news_cache_key("art_cache_1", "en", "hi", raw_txt)
        save_cached_news_translation(
            cache_key=ckey,
            article_id="art_cache_1",
            source_lang="en",
            target_lang="hi",
            source_hash=thash,
            translated_text="सुप्रीम कोर्ट ने आज अहम फैसला सुनाया",
            provider="MyMemory",
            db_path=self.tmp_db.name,
        )
        res = translate_text(raw_txt, target_language="hi", source_language="en", article_id="art_cache_1", db_path=self.tmp_db.name)
        self.assertTrue(res["success"])
        self.assertTrue(res["translated"])
        self.assertEqual(res["translated_text"], "सुप्रीम कोर्ट ने आज अहम फैसला सुनाया")

    def test_05_topics_preserve_original_filter_keyword(self):
        set_custom_translation_backend(lambda text, src, tgt: "ಕ್ರಿಕೆಟ್" if text == "Cricket" else text)
        topics = [("Cricket", 12)]
        res = translate_topics_batch(topics, "kn", db_path=self.tmp_db.name)
        self.assertEqual(res[0]["topic"], "Cricket")
        self.assertEqual(res[0]["display_topic"], "ಕ್ರಿಕೆಟ್")
        self.assertEqual(res[0]["count"], 12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
