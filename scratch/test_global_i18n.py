"""
Unit and integration tests for TruthLens Global Multilingual Website Interface.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from translations import (
    DEFAULT_LANGUAGE,
    TRANSLATIONS,
    UI_LANGUAGES,
    get_current_ui_language,
    set_current_ui_language,
    t,
)


class TestGlobalTranslations(unittest.TestCase):
    """Test suite for centralized UI internationalization."""

    def test_supported_languages(self):
        """Check all 4 target languages are supported."""
        self.assertIn("en", UI_LANGUAGES)
        self.assertIn("hi", UI_LANGUAGES)
        self.assertIn("kn", UI_LANGUAGES)
        self.assertIn("mr", UI_LANGUAGES)
        self.assertEqual(len(UI_LANGUAGES), 4)

    def test_key_parity_across_languages(self):
        """Ensure all 4 languages have the exact same set of translation keys."""
        en_keys = set(TRANSLATIONS["en"].keys())
        for lang_code in ["hi", "kn", "mr"]:
            lang_keys = set(TRANSLATIONS[lang_code].keys())
            missing_in_lang = en_keys - lang_keys
            extra_in_lang = lang_keys - en_keys
            self.assertEqual(
                missing_in_lang,
                set(),
                f"Language '{lang_code}' is missing keys present in English: {missing_in_lang}",
            )
            self.assertEqual(
                extra_in_lang,
                set(),
                f"Language '{lang_code}' has extra keys not in English: {extra_in_lang}",
            )

    def test_no_empty_translations(self):
        """Ensure no translation entry is empty or None."""
        for lang_code, trans_dict in TRANSLATIONS.items():
            for key, val in trans_dict.items():
                self.assertIsNotNone(val, f"Key '{key}' in '{lang_code}' is None")
                self.assertTrue(len(str(val).strip()) > 0, f"Key '{key}' in '{lang_code}' is empty")

    def test_fallback_behavior(self):
        """Verify fallback to English when a non-existent language or key is requested."""
        # Non-existent language falls back to English
        res = t("hero_title", lang="xx")
        self.assertEqual(res, "TruthLens")

        # Unknown key returns fallback default or key itself
        res = t("non_existent_key_12345", default="Fallback Default")
        self.assertEqual(res, "Fallback Default")

        res = t("non_existent_key_12345")
        self.assertEqual(res, "non_existent_key_12345")

    def test_formatting_interpolation(self):
        """Verify string formatting with placeholders works in all 4 languages."""
        for lang_code in ["en", "hi", "kn", "mr"]:
            msg = t("progress_fake_prob_text", lang=lang_code, prob=87.5)
            self.assertIn("87.5", msg)

            msg = t("lime_caption_samples", lang=lang_code, samples=500, features=10)
            self.assertIn("500", msg)
            self.assertIn("10", msg)

            msg = t("leakage_bullet_real", lang=lang_code, count=21378, total=21417, pct=99.8)
            self.assertIn("21,378", msg)
            self.assertIn("99.8", msg)

    def test_language_content_uniqueness(self):
        """Verify that translated strings differ from English for key hero/navigation elements."""
        sample_keys = [
            "nav_home",
            "nav_dataset_analytics",
            "nav_model_evaluation",
            "nav_about",
            "nav_methodology",
            "nav_limitations",
            "hero_title",
            "hero_subtitle",
            "btn_analyze_news",
            "tab_direct_text",
            "real_title",
            "fake_title",
        ]
        for key in sample_keys:
            en_val = TRANSLATIONS["en"][key]
            for lang_code in ["hi", "kn", "mr"]:
                val = TRANSLATIONS[lang_code][key]
                # Non-English translations for these keys should not be identical to English
                # (except brand name TruthLens which is preserved)
                if key != "hero_title":
                    self.assertNotEqual(
                        val,
                        en_val,
                        f"Key '{key}' in '{lang_code}' is identically English: '{val}'",
                    )


if __name__ == "__main__":
    unittest.main()
