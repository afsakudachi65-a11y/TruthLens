"""
news_feed.py
============
RSS feed parser, sanitizer, and normalizer for TruthLens.
Fetches public RSS feeds securely, applies SSRF and payload size protections,
cleans HTML summaries, extracts optional thumbnail media, and normalizes
articles for browsing and direct TruthLens v5 analysis.
"""

import calendar
import datetime
import html
import re
import urllib.parse
import zoneinfo
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional

INDIA_TZ = zoneinfo.ZoneInfo("Asia/Kolkata")

import feedparser
import requests
from bs4 import BeautifulSoup

from news_sources import NEWS_FEEDS, get_all_feeds
from url_extractor import (
    BROWSER_USER_AGENT,
    DEFAULT_CONNECT_TIMEOUT,
    DEFAULT_READ_TIMEOUT,
    URLSecurityError,
    validate_url_security,
)

# Hard limits for feed retrieval
MAX_FEED_RESPONSE_BYTES = 3 * 1024 * 1024  # 3 MB max per feed
FEED_REQUEST_TIMEOUT = (DEFAULT_CONNECT_TIMEOUT, DEFAULT_READ_TIMEOUT)


def sanitize_text(text: Optional[str]) -> str:
    """
    Sanitize text from RSS feeds by stripping raw HTML tags, unescaping entities,
    and collapsing whitespace. Prevents script injection and broken layouts.
    """
    if not text or not isinstance(text, str):
        return ""

    # Parse with BeautifulSoup to strip HTML markup
    soup = BeautifulSoup(text, "html.parser")
    # Remove script, style, iframe elements completely
    for tag in soup(["script", "style", "iframe", "object", "embed"]):
        tag.decompose()

    clean_text = soup.get_text(" ", strip=True)
    clean_text = html.unescape(clean_text)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    return clean_text


def canonicalize_article_url(url_string: str) -> str:
    """
    Canonicalize article URLs by removing tracking query parameters
    (e.g., utm_*, at_medium, at_campaign) and fragments for reliable deduplication.
    """
    if not url_string or not isinstance(url_string, str):
        return ""

    try:
        parsed = urllib.parse.urlsplit(url_string.strip())
        # Filter tracking query parameters
        tracking_params = {
            "utm_source", "utm_medium", "utm_campaign", "utm_term",
            "utm_content", "at_medium", "at_campaign", "ref", "source",
        }
        queries = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        clean_queries = [
            (k, v) for k, v in queries if k.lower() not in tracking_params
        ]
        new_query = urllib.parse.urlencode(clean_queries)
        # Rebuild without fragment
        clean_url = urllib.parse.urlunsplit((
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            parsed.path.rstrip("/"),
            new_query,
            "",
        ))
        return clean_url
    except Exception:
        return url_string.strip()


def extract_entry_image_url(entry: Any) -> Optional[str]:
    """
    Safely extract a permitted article image URL from an RSS entry.
    Checks media_content, media_thumbnail, and enclosures.
    """
    candidates = []

    # 1. Check media_content
    media_content = entry.get("media_content", [])
    if isinstance(media_content, list):
        for media in media_content:
            if isinstance(media, dict) and media.get("url"):
                medium = media.get("medium", "")
                mtype = media.get("type", "")
                if medium == "image" or "image" in mtype or any(media.get("url", "").lower().endswith(ext) for ext in [".jpg", ".jpeg", ".png", ".webp"]):
                    candidates.append(media["url"])

    # 2. Check media_thumbnail
    media_thumbnail = entry.get("media_thumbnail", [])
    if isinstance(media_thumbnail, list):
        for thumb in media_thumbnail:
            if isinstance(thumb, dict) and thumb.get("url"):
                candidates.append(thumb["url"])

    # 3. Check enclosures
    enclosures = entry.get("enclosures", [])
    if isinstance(enclosures, list):
        for enc in enclosures:
            if isinstance(enc, dict) and enc.get("url") and "image" in enc.get("type", ""):
                candidates.append(enc["url"])

    # Validate candidates (must be https or http and clean URL)
    for cand in candidates:
        if isinstance(cand, str) and cand.startswith(("http://", "https://")):
            # Simple sanitization to prevent javascript/data schemes
            if not re.search(r"^(https?://)", cand, re.IGNORECASE):
                continue
            return cand

    return None


def parse_publication_date(entry: Any) -> tuple[Optional[str], Optional[datetime.datetime]]:
    """
    Parse publication date into a readable string and datetime object.
    Timestamps are converted to Indian Standard Time (Asia/Kolkata).
    Never invents missing dates.
    """
    # 1. Try struct_time from feedparser
    parsed_time = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed_time:
        try:
            timestamp = calendar.timegm(parsed_time)
            dt_utc = datetime.datetime.fromtimestamp(timestamp, tz=datetime.timezone.utc)
            dt_ist = dt_utc.astimezone(INDIA_TZ)
            formatted = dt_ist.strftime("%d %b %Y, %I:%M %p IST")
            return formatted, dt_ist
        except Exception:
            pass

    # 2. Try raw published string parsing
    raw_date = entry.get("published") or entry.get("updated")
    if raw_date and isinstance(raw_date, str):
        try:
            dt = parsedate_to_datetime(raw_date)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            dt_ist = dt.astimezone(INDIA_TZ)
            formatted = dt_ist.strftime("%d %b %Y, %I:%M %p IST")
            return formatted, dt_ist
        except Exception:
            return raw_date.strip(), None

    return None, None


def normalize_feed_entry(entry: Any, feed_meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Normalize an individual RSS feed entry into a standard TruthLens article object.
    Validates article URL and sanitizes all displayed textual fields.
    """
    raw_title = entry.get("title", "")
    title = sanitize_text(raw_title)
    if not title:
        return None

    # Get article link
    url = entry.get("link", "")
    if not url and entry.get("links"):
        for link_obj in entry["links"]:
            if isinstance(link_obj, dict) and link_obj.get("rel") == "alternate":
                url = link_obj.get("href", "")
                break
            elif isinstance(link_obj, dict) and link_obj.get("href"):
                url = link_obj["href"]

    if not url or not isinstance(url, str) or not url.startswith(("http://", "https://")):
        return None

    # Get description / summary safely
    raw_desc = ""
    if entry.get("summary"):
        raw_desc = entry.get("summary")
    elif entry.get("description"):
        raw_desc = entry.get("description")
    elif isinstance(entry.get("content"), list) and entry.get("content"):
        first_content = entry["content"][0]
        if isinstance(first_content, dict):
            raw_desc = first_content.get("value", "")
    description = sanitize_text(raw_desc)

    # Parse date
    published_str, published_dt = parse_publication_date(entry)

    # Extract image
    image_url = extract_entry_image_url(entry)

    # Canonical URL for deduplication
    canonical_url = canonicalize_article_url(url)

    article_id = f"{feed_meta.get('id', 'feed')}_{hash(canonical_url) & 0xFFFFFFFF:08x}"

    # Default and verified country/location metadata
    pub_country = feed_meta.get("publisher_country", "India" if feed_meta.get("region") == "India" else "Unknown")
    lang_source = feed_meta.get("language_source", "Publisher RSS feed metadata")

    return {
        "id": article_id,
        "title": title,
        "description": description,
        "url": url,
        "canonical_url": canonical_url,
        "source": feed_meta.get("publisher", "Unknown Publisher"),
        "publisher": feed_meta.get("publisher", "Unknown Publisher"),
        "publisher_country": pub_country,
        "feed_name": feed_meta.get("name", ""),
        "region": feed_meta.get("region", "National"),
        "category": feed_meta.get("category", "General"),
        "article_country": "Unknown / Not identified",
        "article_location": "Not independently identified",
        "language": feed_meta.get("language", "en"),
        "language_source": lang_source,
        "published": published_str,
        "published_dt": published_dt,
        "image_url": image_url,
        "attribution": feed_meta.get("attribution", ""),
    }


def fetch_feed_data_securely(feed_url: str) -> tuple[bool, str, Optional[str]]:
    """
    Fetch raw RSS XML data securely:
    - Validates URL security (blocks SSRF to private/loopback/cloud metadata)
    - Enforces max payload size (3 MB)
    - Enforces timeouts
    """
    try:
        normalized_url, hostname, port = validate_url_security(feed_url)
    except URLSecurityError as sec_err:
        return False, "", f"Security validation rejected RSS feed URL: {sec_err}"
    except Exception as err:
        return False, "", f"Failed to validate feed URL: {err}"

    session = requests.Session()
    session.headers.update({
        "User-Agent": BROWSER_USER_AGENT,
        "Accept": "application/rss+xml, application/rdf+xml, application/atom+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
    })

    try:
        response = session.get(
            normalized_url,
            timeout=FEED_REQUEST_TIMEOUT,
            stream=True,
            allow_redirects=True,
        )

        # Enforce content size limit while streaming
        content_chunks = []
        total_bytes = 0
        for chunk in response.iter_content(chunk_size=16384):
            total_bytes += len(chunk)
            if total_bytes > MAX_FEED_RESPONSE_BYTES:
                response.close()
                return False, "", f"Feed payload exceeded maximum allowed size of {MAX_FEED_RESPONSE_BYTES // (1024*1024)} MB."
            content_chunks.append(chunk)

        if response.status_code >= 400:
            return False, "", f"HTTP error {response.status_code} while retrieving feed."

        raw_bytes = b"".join(content_chunks)
        # Decode using response encoding or utf-8 fallback
        encoding = response.encoding or "utf-8"
        try:
            text = raw_bytes.decode(encoding, errors="replace")
        except Exception:
            text = raw_bytes.decode("utf-8", errors="replace")

        return True, text, None

    except requests.exceptions.Timeout:
        return False, "", "Connection timed out while fetching RSS feed."
    except requests.exceptions.RequestException as req_err:
        return False, "", f"Network error retrieving feed: {req_err}"
    except Exception as err:
        return False, "", f"Unexpected error retrieving feed: {err}"


def fetch_feed_entries(
    feed_config: Dict[str, Any],
    max_entries: int = 30,
) -> List[Dict[str, Any]]:
    """
    Fetch and parse entries for a single feed configuration.
    Returns a list of normalized article dictionaries.
    """
    feed_url = feed_config.get("url", "")
    if not feed_url:
        return []

    success, xml_content, error_msg = fetch_feed_data_securely(feed_url)
    if not success or not xml_content:
        # Gracefully handle unavailable source
        return []

    try:
        parsed = feedparser.parse(xml_content)
    except Exception:
        return []

    # Check for feedparser bozo flag (malformed XML), but extract valid entries if present
    entries = getattr(parsed, "entries", [])
    if not entries:
        return []

    normalized_articles = []
    for entry in entries[:max_entries]:
        norm = normalize_feed_entry(entry, feed_config)
        if norm:
            normalized_articles.append(norm)

    return normalized_articles


def deduplicate_articles(articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Deduplicate article list using canonicalized URLs and exact lowercased titles.
    Preserves original order.
    """
    seen_urls = set()
    seen_titles = set()
    unique = []

    for art in articles:
        can_url = art.get("canonical_url", "")
        title_norm = art.get("title", "").strip().lower()

        if can_url and can_url in seen_urls:
            continue
        if title_norm and title_norm in seen_titles:
            continue

        if can_url:
            seen_urls.add(can_url)
        if title_norm:
            seen_titles.add(title_norm)
        unique.append(art)

    return unique


def sort_articles_by_date(
    articles: List[Dict[str, Any]],
    descending: bool = True,
) -> List[Dict[str, Any]]:
    """
    Sort articles by publication date. Articles without parsed publication date
    are placed at the end.
    """
    epoch_min = datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)

    def sort_key(art: Dict[str, Any]) -> datetime.datetime:
        dt = art.get("published_dt")
        if isinstance(dt, datetime.datetime):
            if dt.tzinfo is None:
                return dt.replace(tzinfo=datetime.timezone.utc)
            return dt
        return epoch_min

    return sorted(articles, key=sort_key, reverse=descending)


def fetch_all_configured_feeds(
    sources: Optional[List[Dict[str, Any]]] = None,
    max_entries_per_feed: int = 15,
) -> List[Dict[str, Any]]:
    """
    Fetch entries from all configured feeds in parallel, normalize, deduplicate, and sort them.
    Fault-tolerant: failures in individual feeds do not abort the aggregation.
    """
    if sources is None:
        sources = get_all_feeds()

    aggregated = []
    from concurrent.futures import ThreadPoolExecutor, as_completed

    # Concurrently fetch feeds with bounded worker pool
    num_workers = min(16, len(sources) or 1)
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        future_to_cfg = {
            executor.submit(fetch_feed_entries, cfg, max_entries_per_feed): cfg
            for cfg in sources
        }
        for future in as_completed(future_to_cfg):
            try:
                entries = future.result()
                if entries:
                    aggregated.extend(entries)
            except Exception:
                continue

    unique_articles = deduplicate_articles(aggregated)
    sorted_articles = sort_articles_by_date(unique_articles, descending=True)
    return sorted_articles


DAYS_OF_WEEK = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

DATE_FILTER_MODES = [
    "all",
    "today",
    "yesterday",
    "this_week",
    "this_month",
    "specific_date",
    "day_of_week",
    "custom_range",
]

COMMON_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "also", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
    "by", "can", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't", "doing",
    "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here", "here's", "hers", "herself",
    "him", "himself", "his", "how", "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is",
    "isn't", "it", "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself", "no",
    "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves",
    "out", "over", "own", "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so",
    "some", "such", "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then", "there",
    "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this", "those", "through", "to",
    "too", "under", "until", "up", "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which", "while", "who", "who's",
    "whom", "why", "why's", "with", "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've",
    "your", "yours", "yourself", "yourselves",
    # Common news generic filler words
    "news", "says", "said", "report", "reports", "reported", "live", "updates", "update", "watch",
    "video", "india", "world", "today", "first", "year", "time", "amid", "over", "after", "into", "new",
    "govt", "government", "minister", "prime", "chief", "will", "take", "make", "back", "state",
    "center", "centre", "ahead", "told", "case", "high", "court", "article", "headline", "daily",
}


def get_article_india_date(art: Dict[str, Any]) -> tuple[Optional[datetime.date], Optional[str]]:
    """
    Convert article published_dt to Indian Standard Time (Asia/Kolkata) calendar date and weekday name.
    """
    dt = art.get("published_dt")
    if isinstance(dt, datetime.datetime):
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=INDIA_TZ)
        ist_dt = dt.astimezone(INDIA_TZ)
        return ist_dt.date(), ist_dt.strftime("%A")
    return None, None


# Backward-compatible alias
get_article_local_date = get_article_india_date


def matches_date_filter(
    art: Dict[str, Any],
    date_mode: str = "all",
    specific_date: Optional[datetime.date] = None,
    day_of_week: Optional[str] = None,
    start_date: Optional[datetime.date] = None,
    end_date: Optional[datetime.date] = None,
    now_local: Optional[datetime.datetime] = None,
) -> bool:
    """
    Check if article publication date matches the chosen date filtering mode in Asia/Kolkata timezone.
    Handles timezone conversion and missing dates safely.
    Strictly excludes today's articles when date_mode is 'yesterday'.
    Articles without valid publication dates evaluate to False for all specific date filters.
    """
    if date_mode == "all":
        return True

    art_date, art_weekday = get_article_india_date(art)
    if art_date is None:
        # Article has no parsed publication date - excluded from all specific date filters
        return False

    if now_local is None:
        now_local = datetime.datetime.now(INDIA_TZ)
    elif now_local.tzinfo is None:
        now_local = now_local.replace(tzinfo=INDIA_TZ)
    else:
        now_local = now_local.astimezone(INDIA_TZ)

    today_date = now_local.date()

    if date_mode == "today":
        return art_date == today_date

    if date_mode == "yesterday":
        yesterday_date = today_date - datetime.timedelta(days=1)
        return art_date == yesterday_date

    if date_mode == "this_week":
        # Strict ISO calendar week comparison in IST
        return art_date.isocalendar()[:2] == today_date.isocalendar()[:2]

    if date_mode == "this_month":
        # Strict calendar month and year comparison in IST
        return art_date.year == today_date.year and art_date.month == today_date.month

    if date_mode == "specific_date":
        if specific_date is None:
            return True
        return art_date == specific_date

    if date_mode == "day_of_week":
        if not day_of_week:
            return True
        return (art_weekday or "").strip().lower() == day_of_week.strip().lower()

    if date_mode == "custom_range":
        if start_date and art_date < start_date:
            return False
        if end_date and art_date > end_date:
            return False
        return True

    return True


def get_unique_publishers(articles: List[Dict[str, Any]]) -> List[str]:
    """Return sorted unique list of publisher names from currently available articles."""
    pubs = set()
    for art in articles:
        src = art.get("source") or art.get("publisher")
        if src:
            pubs.add(src.strip())
    return sorted(list(pubs))


def extract_trending_topics(
    articles: List[Dict[str, Any]],
    top_n: int = 10,
) -> List[tuple[str, int]]:
    """
    Extract meaningful trending keywords/topics from available article titles and descriptions.
    Counts unique articles mentioning each keyword to avoid double counting.
    """
    from collections import Counter
    topic_doc_counts = Counter()

    for art in articles:
        text = f"{art.get('title', '')} {art.get('description', '')}"
        words = re.findall(r"\b[A-Za-z]{4,}\b", text)
        seen_in_doc = set()
        for w in words:
            w_lower = w.lower()
            if w_lower not in COMMON_STOPWORDS and len(w_lower) >= 4:
                capitalized = w.capitalize()
                seen_in_doc.add(capitalized)
        for term in seen_in_doc:
            topic_doc_counts[term] += 1

    return topic_doc_counts.most_common(top_n)


CATEGORY_ALIASES = {
    "all": ["all", "all news"],
    "all news": ["all", "all news"],
    "national": ["national", "india"],
    "international": ["international", "world", "global"],
    "politics": ["politics", "politics & governance", "governance", "political"],
    "sports": ["sports", "sport"],
    "technology": ["technology", "technology & science", "tech"],
    "business": ["business", "business & economy", "economy", "markets", "finance"],
    "education": ["education"],
    "health": ["health", "healthcare", "medical"],
    "science": ["science", "technology & science"],
    "entertainment": ["entertainment", "entertainment & arts", "arts", "cinema", "movies", "bollywood", "hollywood"],
    "environment": ["environment", "science & environment", "climate"],
}

CATEGORY_KEYWORDS = {
    "sports": [
        "cricket", "ipl", "wicket", "tournament", "champion", "trophy", "match", "batter",
        "bowler", "football", "goal", "fifa", "olympic", "athlete", "tennis", "badminton",
        "hockey", "stadium", "score", "scores", "league", "chelsea", "arsenal", "bcci",
    ],
    "politics": [
        "election", "parliament", "bjp", "congress", "minister", "prime minister", "cabinet",
        "lok sabha", "rajya sabha", "modi", "rahul gandhi", "senate", "presidential", "white house",
        "democrat", "republican", "legislation", "policy", "mla", "mp", "poll", "polls",
    ],
    "business": [
        "market", "markets", "sensex", "nifty", "shares", "stocks", "wall street", "inflation",
        "economy", "economic", "gdp", "revenue", "quarterly", "profit", "loss", "rbi",
        "federal reserve", "investor", "investors", "startup", "trade", "banking",
    ],
    "technology": [
        "ai", "artificial intelligence", "tech", "technology", "smartphone", "apple", "google",
        "microsoft", "chip", "semiconductor", "cyber", "software", "app", "robot", "cloud",
    ],
    "science": [
        "science", "nasa", "isro", "space", "satellite", "moon", "mars", "galaxy", "telescope",
        "physics", "astronomy", "research", "quantum", "discovery",
    ],
    "entertainment": [
        "movie", "film", "actor", "actress", "box office", "bollywood", "hollywood",
        "trailer", "cinema", "director", "song", "album", "music", "concert", "oscars",
        "emmy", "grammy", "celebrity", "drama",
    ],
    "education": [
        "education", "school", "schools", "college", "colleges", "university", "universities",
        "exam", "exams", "cbse", "ugc", "student", "students", "teacher", "admission",
    ],
    "health": [
        "health", "hospital", "doctor", "disease", "virus", "vaccine", "cancer", "medical",
        "surgery", "patient", "patients", "clinic", "who", "drug", "fda",
    ],
    "environment": [
        "climate", "environment", "pollution", "emission", "emissions", "wildlife", "forest",
        "global warming", "carbon", "renewable", "solar", "cyclone", "flood", "earthquake",
    ],
}


def matches_region(art: Dict[str, Any], selected_region: str) -> bool:
    """Check if article matches selected geographic region ('All', 'India', 'International')."""
    if not selected_region:
        return True
    reg_norm = selected_region.strip().lower()
    if reg_norm in ("all", ""):
        return True
    art_reg = (art.get("region") or "").strip().lower()
    return art_reg == reg_norm


def matches_category(art: Dict[str, Any], selected_category: str) -> bool:
    """
    Intelligently check if article matches selected category.
    Handles 'All News' / 'All', canonical names, aliases, and keyword-based topic
    classification for articles originating from general top stories feeds.
    """
    if not selected_category:
        return True
    sel_norm = selected_category.strip().lower()
    if sel_norm in ("all", "all news", ""):
        return True

    art_cat = (art.get("category") or "").strip().lower()

    # Exact match
    if art_cat == sel_norm:
        return True

    # Known aliases match
    valid_aliases = CATEGORY_ALIASES.get(sel_norm, [sel_norm])
    if art_cat in valid_aliases:
        return True

    # Bidirectional alias group match
    for cat_key, aliases in CATEGORY_ALIASES.items():
        if sel_norm in aliases and art_cat in aliases:
            return True

    # Content keyword fallback for general top stories feeds (e.g. TOI Top, NDTV Top)
    if art_cat in ("national", "international", "world", "general", ""):
        keywords = CATEGORY_KEYWORDS.get(sel_norm, [])
        if keywords:
            text = f"{art.get('title', '')} {art.get('description', '')}".lower()
            for kw in keywords:
                if re.search(r"\b" + re.escape(kw) + r"\b", text):
                    return True

    return False


def filter_articles(
    articles: List[Dict[str, Any]],
    region: str = "All",
    category: str = "All",
    language: str = "all",
    publishers: Optional[List[str]] = None,
    date_mode: str = "all",
    specific_date: Optional[datetime.date] = None,
    day_of_week: Optional[str] = None,
    start_date: Optional[datetime.date] = None,
    end_date: Optional[datetime.date] = None,
    query: str = "",
    now_local: Optional[datetime.datetime] = None,
) -> List[Dict[str, Any]]:
    """
    Filter articles by region, category, language, publishers, date/day, and search query.
    Never silently falls back to unfiltered articles when 0 articles match.
    """
    filtered = []
    query_clean = query.strip().lower() if query else ""
    selected_pubs = set(publishers) if publishers else set()

    for art in articles:
        # Region filter
        if not matches_region(art, region):
            continue

        # Category filter
        if not matches_category(art, category):
            continue

        # Language filter
        if language != "all" and art.get("language", "").lower() != language.lower():
            continue

        # Publisher filter
        if selected_pubs and "All" not in selected_pubs:
            pub_name = art.get("source") or art.get("publisher", "")
            if pub_name not in selected_pubs:
                continue

        # Date & Day filter
        if not matches_date_filter(
            art,
            date_mode=date_mode,
            specific_date=specific_date,
            day_of_week=day_of_week,
            start_date=start_date,
            end_date=end_date,
            now_local=now_local,
        ):
            continue

        # Search query matching in title or description or publisher
        if query_clean:
            title_text = art.get("title", "").lower()
            desc_text = art.get("description", "").lower()
            source_text = (art.get("source") or "").lower()
            if (
                query_clean not in title_text
                and query_clean not in desc_text
                and query_clean not in source_text
            ):
                continue

        filtered.append(art)

    return filtered
