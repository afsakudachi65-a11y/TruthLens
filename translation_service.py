"""
TruthLens Translation Service Module.

Provides no-cost translation wrappers for non-English news articles (Hindi,
Kannada, Marathi) into English prior to inference by the English-trained v5 model.
Includes text chunking to respect provider character limits, timeout protection,
and deterministic testing hooks.
"""

import hashlib
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from language_processor import LANGUAGE_NAMES, SUPPORTED_LANGUAGES

_TRANSLATION_CACHE: Dict[str, Dict[str, Any]] = {}
_MAX_TRANSLATION_CACHE_ENTRIES = 600
_CACHE_LOCK = threading.Lock()
_HTTP_SESSION = requests.Session()


def clear_translation_cache() -> None:
    """Clear in-memory translation cache."""
    _TRANSLATION_CACHE.clear()

# Language mapping for MyMemory provider
MYMEMORY_LANG_MAP: Dict[str, str] = {
    "hi": "hi-IN",
    "kn": "kn-IN",
    "mr": "mr-IN",
    "en": "en-GB",
}

# Provider limitations and transparency notice
TRANSLATION_TRANSPARENCY_NOTICE: str = (
    "TruthLens uses a public, no-cost translation service (MyMemory) to translate "
    "non-English articles into English. Public translation endpoints are subject to "
    "daily rate limits and network variability. Translations may alter context, "
    "nuance, or specific terminology. Review and edit the translated text before analysis."
)

# Custom translation hook for deterministic testing
_CUSTOM_TRANSLATION_BACKEND: Optional[Callable[[str, str, str], str]] = None


def set_custom_translation_backend(
    backend_fn: Optional[Callable[[str, str, str], str]]
) -> None:
    """
    Register a custom or mock translation function for automated testing.
    Signature: backend_fn(text, source_lang, target_lang) -> str
    Pass None to revert to standard live providers.
    """
    global _CUSTOM_TRANSLATION_BACKEND
    _CUSTOM_TRANSLATION_BACKEND = backend_fn


# ============================================================================
# Custom Exception Hierarchy
# ============================================================================

class TranslationError(Exception):
    """Base exception for translation service failures."""
    pass


class UnsupportedLanguageError(TranslationError):
    """Raised when an unsupported language is requested for translation."""
    pass


class TranslationNetworkError(TranslationError):
    """Raised when network connectivity fails during translation."""
    pass


class TranslationEmptyError(TranslationError):
    """Raised when the translation service returns empty or null text."""
    pass


# ============================================================================
# Text Chunking Utility
# ============================================================================

def chunk_text_for_translation(text: str, max_chars: int = 400) -> List[str]:
    """
    Split text into bounded chunks along sentence and paragraph boundaries
    to respect the 500-character limit of free translation APIs.

    Args:
        text: Input string in Hindi, Kannada, Marathi, or other language.
        max_chars: Maximum character length per chunk (default 400).

    Returns:
        List of non-empty text chunks.
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= max_chars:
        return [cleaned]

    # Split by paragraph first
    paragraphs = [p.strip() for p in cleaned.split("\n") if p.strip()]
    chunks: List[str] = []

    for para in paragraphs:
        if len(para) <= max_chars:
            chunks.append(para)
            continue

        # Split along sentence boundaries: Devanagari purna viram (।), period, question mark, exclamation
        sentences = re.split(r"(?<=[।\.\?\!\n])\s*", para)
        current_chunk = ""

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue

            if len(current_chunk) + len(sent) + 1 <= max_chars:
                current_chunk = f"{current_chunk} {sent}".strip()
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                if len(sent) <= max_chars:
                    current_chunk = sent
                else:
                    # Hard-wrap words if an individual sentence exceeds max_chars
                    words = sent.split()
                    w_chunk = ""
                    for w in words:
                        if len(w_chunk) + len(w) + 1 <= max_chars:
                            w_chunk = f"{w_chunk} {w}".strip()
                        else:
                            if w_chunk:
                                chunks.append(w_chunk)
                            w_chunk = w
                    current_chunk = w_chunk

        if current_chunk:
            chunks.append(current_chunk)

    return chunks


# ============================================================================
# Translation Execution
# ============================================================================

def _execute_mymemory_translation(chunk: str, source_lang: str) -> str:
    """Translate a single chunk using MyMemoryTranslator."""
    from deep_translator import MyMemoryTranslator

    src_code = MYMEMORY_LANG_MAP.get(source_lang, source_lang)
    tgt_code = MYMEMORY_LANG_MAP.get("en", "en-GB")

    translator = MyMemoryTranslator(source=src_code, target=tgt_code)
    translated_text = translator.translate(chunk)
    if not translated_text or not translated_text.strip():
        raise TranslationEmptyError("MyMemory returned an empty translation.")
    return translated_text.strip()


def _execute_google_translation(chunk: str, source_lang: str) -> str:
    """Fallback translator using GoogleTranslator."""
    from deep_translator import GoogleTranslator

    translator = GoogleTranslator(source=source_lang, target="en")
    translated_text = translator.translate(chunk)
    if not translated_text or not translated_text.strip():
        raise TranslationEmptyError("GoogleTranslator returned an empty translation.")
    return translated_text.strip()


def translate_to_english(
    text: str,
    source_language: str,
) -> Dict[str, Any]:
    """
    Translate text into English if non-English (Hindi, Kannada, Marathi).
    Bypasses translation directly if already English.

    Args:
        text: Input text content.
        source_language: Language code ('en', 'hi', 'kn', 'mr').

    Returns:
        Structured result dict:
            - success: bool
            - original_text: str
            - translated_text: str (English text for model consumption)
            - source_language: str
            - source_language_name: str
            - target_language: 'en'
            - translated: bool (True if translation occurred, False if bypassed)
            - provider: Optional[str]
            - chunks_count: int
            - error: Optional[str]
            - warning: Optional[str]
    """
    raw_text = str(text or "").strip()
    source_lang = str(source_language or "").lower()

    result: Dict[str, Any] = {
        "success": False,
        "original_text": raw_text,
        "translated_text": "",
        "source_language": source_lang,
        "source_language_name": LANGUAGE_NAMES.get(source_lang, source_lang.upper()),
        "target_language": "en",
        "translated": False,
        "provider": None,
        "chunks_count": 0,
        "error": None,
        "warning": None,
    }

    if not raw_text:
        result["error"] = "Input text is empty. Nothing to translate."
        return result

    # 1. English text bypasses translation completely
    if source_lang == "en":
        result["success"] = True
        result["translated_text"] = raw_text
        result["translated"] = False
        result["provider"] = "bypass (English source text)"
        return result

    # 2. Check supported translation languages
    if source_lang not in ("hi", "kn", "mr"):
        result["error"] = (
            f"Unsupported language code '{source_lang}' for translation. "
            "TruthLens supports English, Hindi, Kannada, and Marathi."
        )
        return result

    # 2b. Check in-memory translation cache (preserves performance on identical inputs)
    cache_key = f"{source_lang}:{hashlib.sha256(raw_text.encode('utf-8')).hexdigest()}"
    if cache_key in _TRANSLATION_CACHE:
        return dict(_TRANSLATION_CACHE[cache_key])

    # 3. Check custom mock test hook
    if _CUSTOM_TRANSLATION_BACKEND is not None:
        try:
            mock_out = _CUSTOM_TRANSLATION_BACKEND(raw_text, source_lang, "en")
            if not mock_out or not str(mock_out).strip():
                result["error"] = "Translation service returned empty text."
                return result
            result["success"] = True
            result["translated_text"] = str(mock_out).strip()
            result["translated"] = True
            result["provider"] = "mock_custom"
            result["chunks_count"] = 1
            return result
        except Exception as mock_err:
            result["error"] = f"Mock translation failed: {mock_err}"
            return result

    # 4. Live translation with chunking
    chunks = chunk_text_for_translation(raw_text, max_chars=400)
    result["chunks_count"] = len(chunks)

    translated_chunks: List[str] = []
    active_provider = "MyMemory"

    try:
        for chunk in chunks:
            try:
                # Primary: MyMemory
                trans_chunk = _execute_mymemory_translation(chunk, source_lang)
            except Exception as mm_err:
                # Attempt Google fallback
                try:
                    trans_chunk = _execute_google_translation(chunk, source_lang)
                    active_provider = "GoogleTranslator (fallback)"
                except Exception as g_err:
                    raise TranslationError(
                        f"Translation failed on provider MyMemory ({mm_err}) "
                        f"and fallback ({g_err})."
                    ) from mm_err

            translated_chunks.append(trans_chunk)

        final_translated_text = " ".join(translated_chunks).strip()
        if not final_translated_text:
            result["error"] = "Translation returned empty content."
            return result

        result["success"] = True
        result["translated_text"] = final_translated_text
        result["translated"] = True
        result["provider"] = active_provider

        # Store in cache
        if len(_TRANSLATION_CACHE) >= _MAX_TRANSLATION_CACHE_ENTRIES:
            first_k = next(iter(_TRANSLATION_CACHE))
            _TRANSLATION_CACHE.pop(first_k, None)
        _TRANSLATION_CACHE[cache_key] = dict(result)

        return result

    except Exception as exc:
        result["success"] = False
        result["error"] = (
            f"Translation failed: {exc}. "
            "Please check your internet connection or enter the article text directly in English."
        )
        return result


# ============================================================================
# Bidirectional Multilingual News Content Translation (en, hi, kn, mr)
# ============================================================================

VALID_UI_TRANSLATION_TARGETS = {"en", "hi", "kn", "mr"}
_MYMEMORY_API_URL = "https://api.mymemory.translated.net/get"


def _build_news_cache_key(
    article_id: Optional[str],
    source_lang: str,
    target_lang: str,
    raw_text: str,
) -> tuple[str, str]:
    """Build deterministic cache key from article identity, language pair, and source text hash."""
    text_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:24]
    ident = str(article_id or "text").strip()
    if len(ident) > 64:
        ident = hashlib.sha256(ident.encode("utf-8")).hexdigest()[:16]
    return f"{ident}:{source_lang}->{target_lang}:{text_hash}", text_hash


def _execute_mymemory_pair(chunk: str, source_lang: str, target_lang: str) -> str:
    """Translate a text chunk cleanly via pooled MyMemory HTTP endpoint."""
    src_code = source_lang if source_lang in VALID_UI_TRANSLATION_TARGETS else "en"
    tgt_code = target_lang if target_lang in VALID_UI_TRANSLATION_TARGETS else "en"
    resp = _HTTP_SESSION.get(
        _MYMEMORY_API_URL,
        params={"q": chunk, "langpair": f"{src_code}|{tgt_code}"},
        timeout=6.0,
    )
    if resp.status_code != 200:
        raise TranslationNetworkError(f"MyMemory HTTP {resp.status_code}")
    data = resp.json()
    if data.get("responseStatus") not in (200, "200"):
        raise TranslationError(f"MyMemory status {data.get('responseStatus')}: {data.get('responseDetails')}")
    translated = str((data.get("responseData") or {}).get("translatedText") or "").strip()
    if not translated or "MYMEMORY WARNING" in translated.upper():
        raise TranslationEmptyError("MyMemory returned empty or quota-warning response.")
    return translated


def _execute_google_pair(chunk: str, source_lang: str, target_lang: str) -> str:
    """Fallback translation via deep_translator GoogleTranslator."""
    from deep_translator import GoogleTranslator

    src = source_lang if source_lang in VALID_UI_TRANSLATION_TARGETS else "auto"
    translated_text = GoogleTranslator(source=src, target=target_lang).translate(chunk)
    if not translated_text or not str(translated_text).strip():
        raise TranslationEmptyError("GoogleTranslator returned empty text.")
    return str(translated_text).strip()


def translate_text(
    text: str,
    target_language: str,
    source_language: str = "en",
    article_id: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Translate news text dynamically into target_language ('en', 'hi', 'kn', 'mr').
    Preserves original text, caches by (article_id, source_text, target_language) in memory and SQLite,
    and degrades gracefully if translation providers fail.
    """
    raw_text = str(text or "").strip()
    src_lang = str(source_language or "en").lower()
    tgt_lang = str(target_language or "en").lower()
    if src_lang not in VALID_UI_TRANSLATION_TARGETS:
        src_lang = "en"

    res: Dict[str, Any] = {
        "success": False,
        "original_text": raw_text,
        "translated_text": raw_text,
        "source_language": src_lang,
        "target_language": tgt_lang,
        "target_language_name": LANGUAGE_NAMES.get(tgt_lang, tgt_lang.upper()),
        "translated": False,
        "provider": None,
        "error": None,
    }

    if not raw_text:
        res["success"] = True
        return res

    if tgt_lang not in VALID_UI_TRANSLATION_TARGETS:
        res["error"] = f"Unsupported target language '{tgt_lang}'."
        return res

    if src_lang == tgt_lang:
        res["success"] = True
        res["translated"] = False
        res["provider"] = f"bypass ({src_lang})"
        return res

    cache_key, text_hash = _build_news_cache_key(article_id, src_lang, tgt_lang, raw_text)

    # 1. Check in-memory cache (skip when deterministic test hook is active so tests stay isolated)
    if _CUSTOM_TRANSLATION_BACKEND is None:
        with _CACHE_LOCK:
            if cache_key in _TRANSLATION_CACHE:
                return dict(_TRANSLATION_CACHE[cache_key])

        # 2. Check persistent SQLite cache
        try:
            from news_storage import get_cached_news_translation
            db_hit = get_cached_news_translation(cache_key, db_path=db_path)
            if db_hit and db_hit.get("translated_text"):
                res["success"] = True
                res["translated_text"] = db_hit["translated_text"]
                res["translated"] = True
                res["provider"] = db_hit.get("provider", "SQLite Cache")
                with _CACHE_LOCK:
                    _TRANSLATION_CACHE[cache_key] = dict(res)
                return res
        except Exception:
            pass

    # 3. Deterministic mock backend hook for automated testing
    if _CUSTOM_TRANSLATION_BACKEND is not None:
        try:
            mock_out = _CUSTOM_TRANSLATION_BACKEND(raw_text, src_lang, tgt_lang)
            if not mock_out or not str(mock_out).strip():
                res["error"] = "Mock translation returned empty output."
                return res
            res["success"] = True
            res["translated_text"] = str(mock_out).strip()
            res["translated"] = True
            res["provider"] = "mock_custom"
            return res
        except Exception as err:
            res["error"] = f"Translation unavailable: {err}"
            return res

    # 4. Chunked live translation
    chunks = chunk_text_for_translation(raw_text, max_chars=400)
    translated_chunks: List[str] = []
    active_provider = "MyMemory"

    try:
        for chunk in chunks:
            try:
                out_chunk = _execute_mymemory_pair(chunk, src_lang, tgt_lang)
            except Exception as mm_err:
                try:
                    out_chunk = _execute_google_pair(chunk, src_lang, tgt_lang)
                    active_provider = "GoogleTranslator (fallback)"
                except Exception as g_err:
                    raise TranslationError(f"MyMemory ({mm_err}); Google ({g_err})") from mm_err
            translated_chunks.append(out_chunk)

        final_txt = " ".join(translated_chunks).strip()
        if not final_txt:
            res["error"] = "Translation service returned empty output."
            return res

        res["success"] = True
        res["translated_text"] = final_txt
        res["translated"] = True
        res["provider"] = active_provider

        with _CACHE_LOCK:
            if len(_TRANSLATION_CACHE) >= _MAX_TRANSLATION_CACHE_ENTRIES:
                first_k = next(iter(_TRANSLATION_CACHE))
                _TRANSLATION_CACHE.pop(first_k, None)
            _TRANSLATION_CACHE[cache_key] = dict(res)

        try:
            from news_storage import save_cached_news_translation
            save_cached_news_translation(
                cache_key=cache_key,
                article_id=str(article_id or "text"),
                source_lang=src_lang,
                target_lang=tgt_lang,
                source_hash=text_hash,
                translated_text=final_txt,
                provider=active_provider,
                db_path=db_path,
            )
        except Exception:
            pass

        return res
    except Exception as exc:
        res["success"] = False
        res["translated"] = False
        res["translated_text"] = raw_text
        res["error"] = str(exc)
        return res


def translate_news_content(
    article: Dict[str, Any],
    target_language: str,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Return a shallow copy of a news article enriched with translated title & description
    while strictly preserving original_title, original_description, publisher, URL, and date.
    """
    art_copy = dict(article)
    orig_title = str(art_copy.get("original_title") or art_copy.get("title") or "").strip()
    orig_desc = str(art_copy.get("original_description") or art_copy.get("description") or "").strip()
    art_lang = str(art_copy.get("language") or "en").lower()
    tgt_lang = str(target_language or "en").lower()
    art_id = str(art_copy.get("id") or art_copy.get("canonical_url") or art_copy.get("url") or "art")

    art_copy["original_title"] = orig_title
    art_copy["original_description"] = orig_desc

    if tgt_lang not in VALID_UI_TRANSLATION_TARGETS or tgt_lang == art_lang:
        art_copy["display_title"] = orig_title
        art_copy["display_description"] = orig_desc
        art_copy["translated_title"] = orig_title
        art_copy["translated_description"] = orig_desc
        art_copy["translation_target"] = tgt_lang
        art_copy["translation_status"] = "bypass"
        art_copy["translation_provider"] = None
        art_copy["translation_error"] = None
        return art_copy

    t_res = translate_text(
        orig_title,
        target_language=tgt_lang,
        source_language=art_lang,
        article_id=f"{art_id}:title",
        db_path=db_path,
    )
    d_res = (
        translate_text(
            orig_desc,
            target_language=tgt_lang,
            source_language=art_lang,
            article_id=f"{art_id}:desc",
            db_path=db_path,
        )
        if orig_desc
        else {"success": True, "translated_text": "", "translated": False, "provider": None, "error": None}
    )

    if t_res.get("success") and t_res.get("translated"):
        art_copy["translated_title"] = t_res["translated_text"]
        art_copy["translated_description"] = d_res["translated_text"] if d_res.get("success") else orig_desc
        art_copy["display_title"] = art_copy["translated_title"]
        art_copy["display_description"] = art_copy["translated_description"]
        art_copy["translation_status"] = "translated"
        art_copy["translation_provider"] = t_res.get("provider")
        art_copy["translation_error"] = None
    else:
        art_copy["translated_title"] = orig_title
        art_copy["translated_description"] = orig_desc
        art_copy["display_title"] = orig_title
        art_copy["display_description"] = orig_desc
        art_copy["translation_status"] = "unavailable"
        art_copy["translation_provider"] = None
        art_copy["translation_error"] = t_res.get("error") or "Translation unavailable"

    art_copy["translation_target"] = tgt_lang
    return art_copy


def translate_news_articles_batch(
    articles: List[Dict[str, Any]],
    target_language: str,
    max_workers: int = 6,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Concurrently translate a slice of visible news articles without blocking the feed if one fails.
    """
    if not articles:
        return []
    tgt_lang = str(target_language or "en").lower()
    if tgt_lang not in VALID_UI_TRANSLATION_TARGETS:
        return [translate_news_content(a, "en", db_path=db_path) for a in articles]

    # Fast path when all items already match target language
    if all(str(a.get("language") or "en").lower() == tgt_lang for a in articles):
        return [translate_news_content(a, tgt_lang, db_path=db_path) for a in articles]

    results: List[Optional[Dict[str, Any]]] = [None] * len(articles)
    workers = max(1, min(max_workers, len(articles)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fut_to_idx = {
            pool.submit(translate_news_content, art, tgt_lang, db_path): idx
            for idx, art in enumerate(articles)
        }
        for fut in as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            try:
                results[idx] = fut.result()
            except Exception as err:
                fallback_art = dict(articles[idx])
                fallback_art["original_title"] = fallback_art.get("title", "")
                fallback_art["original_description"] = fallback_art.get("description", "")
                fallback_art["display_title"] = fallback_art["original_title"]
                fallback_art["display_description"] = fallback_art["original_description"]
                fallback_art["translation_status"] = "unavailable"
                fallback_art["translation_error"] = str(err)
                results[idx] = fallback_art

    return [r for r in results if r is not None]


_TOPIC_GLOSSARY: Dict[str, Dict[str, str]] = {
    "hi": {
        "years": "वर्ष", "year": "वर्ष", "december": "दिसंबर", "january": "जनवरी",
        "february": "फ़रवरी", "march": "मार्च", "april": "अप्रैल", "may": "मई",
        "june": "जून", "july": "जुलाई", "august": "अगस्त", "september": "सितंबर",
        "october": "अक्टूबर", "november": "नवंबर", "crore": "करोड़", "indian": "भारतीय",
        "india": "भारत", "people": "लोग", "made": "निर्मित", "president": "राष्ट्रपति",
        "police": "पुलिस", "trade": "व्यापार", "three": "तीन", "women": "महिलाएं",
        "court": "न्यायालय", "water": "जल", "cricket": "क्रिकेट", "election": "चुनाव",
        "market": "बाज़ार", "government": "सरकार", "health": "स्वास्थ्य", "climate": "जलवायु",
        "school": "स्कूल", "space": "अंतरिक्ष", "minister": "मंत्री", "parliament": "संसद",
    },
    "kn": {
        "years": "ವರ್ಷಗಳು", "year": "ವರ್ಷ", "december": "ಡಿಸೆಂಬರ್", "january": "ಜನವರಿ",
        "february": "ಫೆಬ್ರವರಿ", "march": "ಮಾರ್ಚ್", "april": "ಏಪ್ರಿಲ್", "may": "ಮೇ",
        "june": "ಜೂನ್", "july": "ಜುಲೈ", "august": "ಆಗಸ್ಟ್", "september": "ಸೆಪ್ಟೆಂಬರ್",
        "october": "ಅಕ್ಟೋಬರ್", "november": "ನವೆಂಬರ್", "crore": "ಕೋಟಿ", "indian": "ಭಾರತೀಯ",
        "india": "ಭಾರತ", "people": "ಜನರು", "made": "ನಿರ್ಮಿತ", "president": "ಅಧ್ಯಕ್ಷರು",
        "police": "ಪೊಲೀಸ್", "trade": "ವ್ಯಾಪಾರ", "three": "ಮೂರು", "women": "ಮಹಿಳೆಯರು",
        "court": "ನ್ಯಾಯಾಲಯ", "water": "ನೀರು", "cricket": "ಕ್ರಿಕೆಟ್", "election": "ಚುನಾವಣೆ",
        "market": "ಮಾರುಕಟ್ಟೆ", "government": "ಸರ್ಕಾರ", "health": "ಆರೋಗ್ಯ", "climate": "ಹವಾಮಾನ",
        "school": "ಶಾಲೆ", "space": "ಬಾಹ್ಯಾಕಾಶ", "minister": "ಸಚಿವರು", "parliament": "ಸಂಸತ್ತು",
    },
    "mr": {
        "years": "वर्षे", "year": "वर्ष", "december": "डिसेंबर", "january": "जानेवारी",
        "february": "फेब्रुवारी", "march": "मार्च", "april": "एप्रिल", "may": "मे",
        "june": "जून", "july": "जुलै", "august": "ऑगस्ट", "september": "सप्टेंबर",
        "october": "ऑक्टोबर", "november": "नोव्हेंबर", "crore": "कोटी", "indian": "भारतीय",
        "india": "भारत", "people": "लोक", "made": "तयार", "president": "अध्यक्ष",
        "police": "पोलीस", "trade": "व्यापार", "three": "तीन", "women": "महिला",
        "court": "न्यायालय", "water": "पाणी", "cricket": "क्रिकेट", "election": "निवडणूक",
        "market": "बाजार", "government": "सरकार", "health": "आरोग्य", "climate": "हवामान",
        "school": "शाळा", "space": "अंतराळ", "minister": "मंत्री", "parliament": "संसद",
    },
}


def translate_topics_batch(
    topics: List[Tuple[str, int]],
    target_language: str,
    max_workers: int = 4,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Translate trending topic labels while keeping the original English topic key for accurate RSS filtering.
    """
    if not topics:
        return []
    tgt_lang = str(target_language or "en").lower()
    if tgt_lang not in VALID_UI_TRANSLATION_TARGETS or tgt_lang == "en":
        return [
            {"topic": topic, "display_topic": topic, "count": cnt, "translated": False}
            for topic, cnt in topics
        ]

    out: List[Dict[str, Any]] = [
        {"topic": topic, "display_topic": topic, "count": cnt, "translated": False}
        for topic, cnt in topics
    ]
    glossary = _TOPIC_GLOSSARY.get(tgt_lang, {})
    pending_indices: List[int] = []
    for idx, (topic, _cnt) in enumerate(topics):
        g_hit = glossary.get(topic.strip().lower())
        if g_hit and _CUSTOM_TRANSLATION_BACKEND is None:
            out[idx]["display_topic"] = g_hit
            out[idx]["translated"] = True
        else:
            pending_indices.append(idx)

    if pending_indices:
        workers = max(1, min(max_workers, len(pending_indices)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fut_to_idx = {
                pool.submit(
                    translate_text,
                    topics[idx][0],
                    tgt_lang,
                    "en",
                    f"topic:{topics[idx][0].lower()}",
                    db_path,
                ): idx
                for idx in pending_indices
            }
            for fut in as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                orig = topics[idx][0]
                try:
                    res = fut.result()
                    if res.get("success") and res.get("translated"):
                        candidate = res["translated_text"].strip()
                        # Guard against isolated-word MyMemory hallucinations
                        if (
                            len(candidate) <= max(len(orig) * 3 + 12, 24)
                            and "?" not in candidate
                        ):
                            out[idx]["display_topic"] = candidate
                            out[idx]["translated"] = True
                except Exception:
                    pass
    return out
