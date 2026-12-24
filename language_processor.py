"""
TruthLens Language Processing and Detection Module.

Supports language identification and script analysis for English, Hindi,
Kannada, and Marathi. Implements multi-layered detection combining Unicode script
analysis, statistical n-gram profiling (via langdetect), and Devanagari lexical
disambiguation (distinguishing Hindi from Marathi).
"""

import re
from typing import Any, Dict, List, Optional, Tuple

# Supported languages
SUPPORTED_LANGUAGES: Dict[str, str] = {
    "auto": "Auto Detect",
    "en": "English",
    "hi": "Hindi (हिंदी)",
    "kn": "Kannada (ಕನ್ನಡ)",
    "mr": "Marathi (मराठी)",
}

LANGUAGE_NAMES: Dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "kn": "Kannada",
    "mr": "Marathi",
    "unknown": "Unknown / Uncertain",
}

# Distinctive lexical markers for Devanagari disambiguation (Hindi vs Marathi)
# Marathi-exclusive or highly characteristic grammatical markers and vocabulary
MARATHI_MARKERS: set = {
    "आहे", "आहेत", "आणि", "नाही", "च्या", "चे", "चा", "ची", "मध्ये",
    "केले", "केली", "केला", "झाले", "झाली", "झाला", "होते", "होती",
    "होता", "नव्हता", "नव्हती", "नव्हते", "तर", "व", "मुळे", "साठी",
    "यांनी", "त्यांनी", "कडून", "पर्यंत", "तसेच", "म्हणून", "असे",
    "इत्यादी", "त्या", "या", "ती", "तो", "ते", "गेल्या", "असून",
    "झालेल्या", "केल्या", "येथे", "सांगितले", "केल्याचे", "यांच्या"
}

# Hindi-exclusive or highly characteristic grammatical markers and vocabulary
HINDI_MARKERS: set = {
    "है", "हैं", "और", "नहीं", "के", "की", "का", "में", "से", "को",
    "पर", "यह", "वह", "था", "थे", "थी", "किया", "किए", "गया", "गई",
    "गए", "रही", "रहा", "रहे", "ने", "हुए", "हुआ", "हुई", "तथा",
    "एवं", "द्वारा", "लेकिन", "किंतु", "परंतु", "इसके", "उनके",
    "कहा", "बताया", "होने", "सकते", "सकता", "सकती", "वाले", "वाली"
}

# Devanagari letter ळ (U+0933) is standard in Marathi and essentially absent in modern Hindi
MARATHI_SPECIFIC_CHAR: str = "\u0933"


def analyze_unicode_script(text: str) -> Dict[str, Any]:
    """
    Analyze the distribution of Unicode scripts in the supplied text.

    Args:
        text: Input text string.

    Returns:
        Dict with character counts and dominant script name.
    """
    if not text:
        return {"dominant_script": "None", "counts": {}, "total_letters": 0}

    devanagari_count = 0
    kannada_count = 0
    latin_count = 0
    other_count = 0

    for ch in text:
        code = ord(ch)
        if not ch.isalnum():
            continue
        if 0x0900 <= code <= 0x097F:
            devanagari_count += 1
        elif 0x0C80 <= code <= 0x0CFF:
            kannada_count += 1
        elif (0x0041 <= code <= 0x005A) or (0x0061 <= code <= 0x007A):
            latin_count += 1
        else:
            other_count += 1

    total_letters = devanagari_count + kannada_count + latin_count + other_count
    if total_letters == 0:
        return {"dominant_script": "None", "counts": {}, "total_letters": 0}

    counts = {
        "Devanagari": devanagari_count,
        "Kannada": kannada_count,
        "Latin": latin_count,
        "Other": other_count,
    }

    dominant_script = max(counts, key=counts.get)
    dominance_ratio = counts[dominant_script] / total_letters

    return {
        "dominant_script": dominant_script,
        "dominance_ratio": dominance_ratio,
        "counts": counts,
        "total_letters": total_letters,
    }


def disambiguate_devanagari(text: str) -> Tuple[str, float, Dict[str, Any]]:
    """
    Disambiguate Devanagari text between Hindi and Marathi using
    letter frequencies, grammatical auxiliary words, and postpositions.

    Args:
        text: Devanagari input text.

    Returns:
        Tuple of (predicted_lang_code, confidence, debug_metrics).
    """
    words = re.findall(r"[\u0900-\u097F]+", text)
    if not words:
        return "hi", 0.50, {"reason": "No Devanagari words found"}

    marathi_score = 0.0
    hindi_score = 0.0

    # 1. Check for the Marathi-specific character ळ (U+0933)
    lla_count = text.count(MARATHI_SPECIFIC_CHAR)
    if lla_count > 0:
        # Strong indicator of Marathi
        marathi_score += lla_count * 3.0

    # 2. Check lexical stopword markers
    marathi_matches = []
    hindi_matches = []
    for w in words:
        if w in MARATHI_MARKERS:
            marathi_score += 1.0
            marathi_matches.append(w)
        if w in HINDI_MARKERS:
            hindi_score += 1.0
            hindi_matches.append(w)

    total_matches = marathi_score + hindi_score
    debug_metrics = {
        "lla_count": lla_count,
        "marathi_score": marathi_score,
        "hindi_score": hindi_score,
        "marathi_matches": marathi_matches[:5],
        "hindi_matches": hindi_matches[:5],
        "total_devanagari_words": len(words),
    }

    if total_matches > 0:
        if marathi_score > hindi_score:
            confidence = min(0.99, 0.60 + (marathi_score / (total_matches + 1)) * 0.39)
            return "mr", round(confidence, 4), debug_metrics
        elif hindi_score > marathi_score:
            confidence = min(0.99, 0.60 + (hindi_score / (total_matches + 1)) * 0.39)
            return "hi", round(confidence, 4), debug_metrics

    # Fallback to general Hindi baseline for Devanagari when no distinctive markers exist
    return "hi", 0.55, debug_metrics


def detect_language(text: str) -> Dict[str, Any]:
    """
    Detect the language of the provided news text among English, Hindi,
    Kannada, and Marathi.

    Combines:
    1. Unicode script categorization (Latin, Devanagari, Kannada).
    2. Statistical n-gram detection (langdetect).
    3. Devanagari lexical disambiguation (Hindi vs Marathi).

    Args:
        text: Input raw or cleaned text.

    Returns:
        Structured result dictionary:
            - language: str ('en', 'hi', 'kn', 'mr', 'unknown')
            - language_name: str
            - confidence: float (0.0 to 1.0)
            - is_reliable: bool
            - script: str ('Latin', 'Devanagari', 'Kannada', 'Mixed', 'None')
            - method: str
            - warning: Optional[str]
    """
    cleaned_input = str(text or "").strip()
    words = cleaned_input.split()

    result: Dict[str, Any] = {
        "language": "unknown",
        "language_name": LANGUAGE_NAMES["unknown"],
        "confidence": 0.0,
        "is_reliable": False,
        "script": "None",
        "method": "none",
        "warning": None,
    }

    if not cleaned_input or len(words) == 0:
        result["warning"] = "Text is empty. Please enter news text to analyze."
        return result

    # 1. Script Analysis
    script_info = analyze_unicode_script(cleaned_input)
    dominant_script = script_info["dominant_script"]
    result["script"] = dominant_script

    if dominant_script == "None" or script_info["total_letters"] < 3:
        result["warning"] = "Text is too short or contains only symbols/punctuation."
        return result

    # 2. Kannada Script -> Unambiguous
    if dominant_script == "Kannada" and script_info["dominance_ratio"] >= 0.50:
        result["language"] = "kn"
        result["language_name"] = LANGUAGE_NAMES["kn"]
        result["confidence"] = round(float(script_info["dominance_ratio"]), 2)
        result["is_reliable"] = len(words) >= 2
        result["method"] = "unicode_script_kannada"
        if not result["is_reliable"]:
            result["warning"] = (
                "Kannada text is very short; manual confirmation is recommended."
            )
        return result

    # 3. Devanagari Script -> Disambiguate Hindi vs Marathi
    if dominant_script == "Devanagari" and script_info["dominance_ratio"] >= 0.50:
        # Try statistical detection via langdetect first
        stat_lang = None
        stat_prob = 0.0
        try:
            import langdetect
            langs = langdetect.detect_langs(cleaned_input)
            for l in langs:
                if l.lang in ("hi", "mr"):
                    stat_lang = l.lang
                    stat_prob = l.prob
                    break
        except Exception:
            pass

        # Run lexical analysis
        lex_lang, lex_conf, lex_debug = disambiguate_devanagari(cleaned_input)

        # Reconcile statistical and lexical signals
        if stat_lang == lex_lang and stat_lang in ("hi", "mr"):
            final_lang = stat_lang
            confidence = min(0.99, round(max(stat_prob, lex_conf), 2))
            method = "devanagari_statistical_and_lexical"
        elif lex_lang in ("hi", "mr") and lex_debug.get("marathi_score", 0) > 0:
            # Lexical marker (like ळ or distinctive Marathi verb) is strong
            final_lang = lex_lang
            confidence = round(lex_conf, 2)
            method = "devanagari_lexical_marker"
        elif stat_lang in ("hi", "mr") and stat_prob >= 0.70:
            final_lang = stat_lang
            confidence = round(stat_prob, 2)
            method = "devanagari_statistical"
        else:
            final_lang = lex_lang
            confidence = 0.60
            method = "devanagari_fallback"

        result["language"] = final_lang
        result["language_name"] = LANGUAGE_NAMES[final_lang]
        result["confidence"] = confidence
        result["is_reliable"] = (len(words) >= 4 and confidence >= 0.65)
        result["method"] = method

        if not result["is_reliable"]:
            result["warning"] = (
                f"Detected {LANGUAGE_NAMES[final_lang]} from Devanagari script, "
                "but text is short. Please verify the language selector above if this is incorrect."
            )
        return result

    # 4. Latin Script / Statistical Evaluation for English
    if dominant_script == "Latin" and script_info["dominance_ratio"] >= 0.60:
        try:
            import langdetect
            langs = langdetect.detect_langs(cleaned_input)
            top = langs[0] if langs else None
            if top and top.lang == "en":
                result["language"] = "en"
                result["language_name"] = LANGUAGE_NAMES["en"]
                result["confidence"] = round(top.prob, 2)
                result["is_reliable"] = (len(words) >= 3 and top.prob >= 0.70)
                result["method"] = "statistical_langdetect_en"
                if not result["is_reliable"]:
                    result["warning"] = "Short English text detected; please confirm selection."
                return result
        except Exception:
            pass

        # Fallback to Latin script ratio
        result["language"] = "en"
        result["language_name"] = LANGUAGE_NAMES["en"]
        result["confidence"] = round(float(script_info["dominance_ratio"]), 2)
        result["is_reliable"] = len(words) >= 4
        result["method"] = "latin_script_fallback"
        return result

    # 5. Non-Latin mixed or unfamiliar script: NEVER silently assume English
    result["language"] = "unknown"
    result["language_name"] = LANGUAGE_NAMES["unknown"]
    result["confidence"] = 0.30
    result["is_reliable"] = False
    result["method"] = "uncertain_mixed_script"
    result["warning"] = (
        "Could not reliably determine the language automatically. "
        "Please manually choose your language from the dropdown."
    )
    return result


def resolve_language_selection(
    selected_option: str,
    text: str,
) -> Dict[str, Any]:
    """
    Resolve effective language by combining the user's selector choice with
    automatic language and script validation.

    Args:
        selected_option: One of 'auto', 'en', 'hi', 'kn', 'mr'.
        text: Input text content.

    Returns:
        Structured resolution dict with target language code, display name,
        auto-detection details, and any mismatch warnings.
    """
    det = detect_language(text)

    if selected_option == "auto":
        resolved_lang = det["language"]
        warning = det["warning"]
        is_manual = False
    else:
        resolved_lang = selected_option
        is_manual = True
        warning = None

        # Cross-check manual selection against detected script for user feedback
        detected_script = det["script"]
        if selected_option == "en" and detected_script in ("Devanagari", "Kannada"):
            warning = (
                f"You selected English, but the text appears to be in {detected_script} script. "
                "Non-English text must be translated before classification by the English model."
            )
        elif selected_option in ("hi", "mr") and detected_script == "Kannada":
            warning = (
                f"You selected {SUPPORTED_LANGUAGES[selected_option]}, but the text is in Kannada script."
            )
        elif selected_option == "kn" and detected_script in ("Devanagari", "Latin"):
            warning = (
                f"You selected Kannada, but the text is in {detected_script} script."
            )

    return {
        "language": resolved_lang,
        "language_name": LANGUAGE_NAMES.get(resolved_lang, "Unknown"),
        "is_manual": is_manual,
        "selected_option": selected_option,
        "detection": det,
        "warning": warning,
        "needs_translation": resolved_lang in ("hi", "kn", "mr"),
    }
