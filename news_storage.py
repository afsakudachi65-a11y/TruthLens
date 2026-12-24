"""
news_storage.py
===============
Lightweight, thread-safe SQLite persistence layer for TruthLens:
1. Bookmarked / Saved News articles
2. News Analysis History

Uses standard library sqlite3 without cloud dependencies or external credentials.
Preserves records across application restarts and Streamlit reruns.
"""

import os
import sqlite3
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Set

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(ROOT_DIR, "truthlens_news.db")


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Return an SQLite connection with row_factory enabled."""
    target_path = db_path or DEFAULT_DB_PATH
    conn = sqlite3.connect(target_path, timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Initialize SQLite database tables for bookmarks and analysis history."""
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS bookmarks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                article_id TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                publisher TEXT,
                published TEXT,
                region TEXT,
                category TEXT,
                language TEXT,
                description TEXT,
                image_url TEXT,
                saved_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                article_title TEXT NOT NULL,
                article_url TEXT,
                publisher TEXT,
                predicted_label TEXT NOT NULL,
                confidence REAL NOT NULL,
                prob_fake REAL,
                prob_real REAL,
                input_method TEXT DEFAULT 'Live News Feed',
                analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS news_translations (
                cache_key TEXT PRIMARY KEY,
                article_id TEXT,
                source_lang TEXT,
                target_lang TEXT NOT NULL,
                source_hash TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                provider TEXT,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


@contextmanager
def db_session(db_path: Optional[str] = None):
    """Context manager that commits and closes connection safely."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# Initialize default database on module load
init_db()


# -----------------------------------------------------------------------------
# BOOKMARKS / SAVED NEWS CRUD
# -----------------------------------------------------------------------------

def add_bookmark(article: Dict[str, Any], db_path: Optional[str] = None) -> bool:
    """
    Save an article to bookmarks.
    Returns True if added, False if already bookmarked.
    """
    article_id = article.get("id") or article.get("url")
    if not article_id:
        return False

    title = article.get("title", "Untitled")
    url = article.get("url", "")
    publisher = article.get("source", article.get("publisher", "Unknown"))
    published = article.get("published", "")
    region = article.get("region", "")
    category = article.get("category", "")
    language = article.get("language", "en")
    description = article.get("description", "")
    image_url = article.get("image_url", "")

    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT OR IGNORE INTO bookmarks (
                    article_id, title, url, publisher, published,
                    region, category, language, description, image_url
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    article_id,
                    title,
                    url,
                    publisher,
                    published,
                    region,
                    category,
                    language,
                    description,
                    image_url,
                ),
            )
            return cursor.rowcount > 0
    except Exception:
        return False


def remove_bookmark(article_id: str, db_path: Optional[str] = None) -> bool:
    """
    Remove an article from bookmarks.
    Returns True if deleted, False if not found.
    """
    if not article_id:
        return False

    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "DELETE FROM bookmarks WHERE article_id = ? OR url = ?",
                (article_id, article_id),
            )
            return cursor.rowcount > 0
    except Exception:
        return False


def is_bookmarked(article_id: str, db_path: Optional[str] = None) -> bool:
    """Check if an article is in bookmarks."""
    if not article_id:
        return False

    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT 1 FROM bookmarks WHERE article_id = ? OR url = ? LIMIT 1",
                (article_id, article_id),
            )
            return cursor.fetchone() is not None
    except Exception:
        return False


def get_bookmarked_ids(db_path: Optional[str] = None) -> Set[str]:
    """Return set of all bookmarked article IDs for fast UI lookup."""
    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT article_id, url FROM bookmarks")
            rows = cursor.fetchall()
            ids = set()
            for row in rows:
                if row["article_id"]:
                    ids.add(row["article_id"])
                if row["url"]:
                    ids.add(row["url"])
            return ids
    except Exception:
        return set()


def get_all_bookmarks(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return all bookmarked articles sorted by saved_at descending."""
    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, article_id, title, url, publisher, published,
                       region, category, language, description, image_url, saved_at
                FROM bookmarks
                ORDER BY id DESC
                """
            )
            rows = cursor.fetchall()
            bookmarks = []
            for row in rows:
                bookmarks.append({
                    "id": row["article_id"],
                    "db_id": row["id"],
                    "title": row["title"],
                    "url": row["url"],
                    "source": row["publisher"],
                    "publisher": row["publisher"],
                    "published": row["published"],
                    "region": row["region"],
                    "category": row["category"],
                    "language": row["language"],
                    "description": row["description"],
                    "image_url": row["image_url"],
                    "saved_at": row["saved_at"],
                })
            return bookmarks
    except Exception:
        return []


# -----------------------------------------------------------------------------
# ANALYSIS HISTORY CRUD
# -----------------------------------------------------------------------------

def add_analysis_history(
    article_title: str,
    article_url: Optional[str],
    publisher: Optional[str],
    predicted_label: str,
    confidence: float,
    prob_fake: Optional[float] = None,
    prob_real: Optional[float] = None,
    input_method: str = "Live News Feed",
    db_path: Optional[str] = None,
) -> int:
    """
    Record an analysis history entry.
    Prevents immediate duplicates on rerun if the exact same URL/title was analyzed in the last minute.
    """
    if not article_title:
        return 0

    clean_url = (article_url or "").strip()
    clean_title = article_title.strip()
    clean_pub = (publisher or "Unknown").strip()

    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            # Duplicate check: within the last 30 seconds for the same title and prediction
            cursor.execute(
                """
                SELECT id FROM analysis_history
                WHERE article_title = ? AND predicted_label = ?
                  AND datetime(analyzed_at) >= datetime('now', '-30 seconds')
                LIMIT 1
                """,
                (clean_title, predicted_label),
            )
            if cursor.fetchone():
                return 0

            cursor.execute(
                """
                INSERT INTO analysis_history (
                    article_title, article_url, publisher,
                    predicted_label, confidence, prob_fake, prob_real, input_method
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_title,
                    clean_url,
                    clean_pub,
                    predicted_label,
                    confidence,
                    prob_fake,
                    prob_real,
                    input_method,
                ),
            )
            return cursor.lastrowid or 0
    except Exception:
        return 0


def get_analysis_history(limit: int = 50, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return recent news analysis history entries sorted by analyzed_at descending."""
    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, article_title, article_url, publisher,
                       predicted_label, confidence, prob_fake, prob_real,
                       input_method, analyzed_at
                FROM analysis_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = cursor.fetchall()
            history = []
            for row in rows:
                history.append({
                    "id": row["id"],
                    "title": row["article_title"],
                    "article_title": row["article_title"],
                    "url": row["article_url"],
                    "article_url": row["article_url"],
                    "publisher": row["publisher"],
                    "predicted_label": row["predicted_label"],
                    "confidence": row["confidence"],
                    "prob_fake": row["prob_fake"],
                    "prob_real": row["prob_real"],
                    "input_method": row["input_method"],
                    "analyzed_at": row["analyzed_at"],
                })
            return history
    except Exception:
        return []


def clear_analysis_history(db_path: Optional[str] = None) -> int:
    """Clear all analysis history entries. Returns number of records deleted."""
    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM analysis_history")
            return cursor.rowcount
    except Exception:
        return 0


# -----------------------------------------------------------------------------
# PERSISTENT NEWS TRANSLATION CACHE
# -----------------------------------------------------------------------------

def get_cached_news_translation(
    cache_key: str,
    db_path: Optional[str] = None,
) -> Optional[Dict[str, str]]:
    """Retrieve a cached translation record by cache_key if present."""
    if not cache_key:
        return None
    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT translated_text, provider, target_lang, source_hash
                FROM news_translations
                WHERE cache_key = ?
                LIMIT 1
                """,
                (cache_key,),
            )
            row = cursor.fetchone()
            if row:
                return {
                    "translated_text": row["translated_text"],
                    "provider": row["provider"] or "SQLite Cache",
                    "target_lang": row["target_lang"],
                    "source_hash": row["source_hash"],
                }
            return None
    except Exception:
        return None


def save_cached_news_translation(
    cache_key: str,
    article_id: str,
    source_lang: str,
    target_lang: str,
    source_hash: str,
    translated_text: str,
    provider: str = "MyMemory",
    db_path: Optional[str] = None,
) -> None:
    """Persist a translated news string into SQLite cache."""
    if not cache_key or not translated_text:
        return
    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT OR REPLACE INTO news_translations (
                    cache_key, article_id, source_lang, target_lang,
                    source_hash, translated_text, provider, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                (
                    cache_key,
                    article_id or "",
                    source_lang or "en",
                    target_lang,
                    source_hash,
                    translated_text,
                    provider or "MyMemory",
                ),
            )
    except Exception:
        pass


def clear_news_translations_cache(db_path: Optional[str] = None) -> int:
    """Clear persisted news translations from SQLite."""
    try:
        with db_session(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM news_translations")
            return cursor.rowcount
    except Exception:
        return 0
