"""
evidence_checker.py
===================
Modular Real News Discovery & Evidence-Based Verification engine for TruthLens.

Important design principles:
1. Preserves the existing v5 ML prediction pipeline completely untouched.
2. Uses only free, public, SSRF-validated HTTPS/HTTP RSS and article endpoints
   (Bing News Search RSS, Google News Search RSS, IFCN fact-checking RSS feeds,
   and TruthLens curated RSS feeds) plus secure article extraction.
3. Never fabricates headlines, publishers, dates, quotations, winners, or URLs.
4. Distinguishes syndicated copies from independent reporting and distinguishes
   model predictions from retrieved real-world evidence.
"""

from __future__ import annotations

import hashlib
import html
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import feedparser
import requests

from news_feed import (
    BROWSER_USER_AGENT,
    canonicalize_article_url,
    parse_publication_date,
    sanitize_text,
)
from url_extractor import URLSecurityError, extract_news_from_url, validate_url_security

# Exact evidence status constants specified in requirements
STATUS_MULTIPLE_SUPPORT = "Multiple Independent Sources Support"
STATUS_OFFICIAL_FOUND = "Official Source Found"
STATUS_CONFLICTING = "Conflicting Reports"
STATUS_INSUFFICIENT = "Insufficient Evidence"
STATUS_NO_REPORTS = "No Matching Reports Found"

EVIDENCE_CACHE_TTL_SECONDS = 900  # 15 minutes
SEARCH_TIMEOUT = (4.0, 6.0)
MAX_SEARCH_RSS_BYTES = 2 * 1024 * 1024  # 2 MB limit per search response
MAX_CANDIDATE_EXTRACTIONS = 4

# Free public IFCN & verification RSS feeds checked alongside news search
FACT_CHECK_RSS_FEEDS: List[Dict[str, str]] = [
    {"publisher": "Alt News", "url": "https://www.altnews.in/feed/", "tier": "fact_checker"},
    {"publisher": "BOOM FactCheck", "url": "https://www.boomlive.in/feed", "tier": "fact_checker"},
    {"publisher": "Snopes", "url": "https://www.snopes.com/feed/", "tier": "fact_checker"},
    {"publisher": "FactCheck.org", "url": "https://www.factcheck.org/feed/", "tier": "fact_checker"},
]

OFFICIAL_DOMAIN_SUFFIXES = (".gov", ".gov.in", ".nic.in", ".edu", ".ac.in", ".int")
OFFICIAL_EXACT_DOMAINS = {
    "pib.gov.in",
    "isro.gov.in",
    "rbi.org.in",
    "who.int",
    "un.org",
    "nasa.gov",
    "cdc.gov",
    "nih.gov",
    "eci.gov.in",
    "icmr.gov.in",
    "mohfw.gov.in",
}

FACT_CHECK_DOMAINS = {
    "altnews.in",
    "boomlive.in",
    "snopes.com",
    "factcheck.org",
    "politifact.com",
    "vishvasnews.com",
    "factcrescendo.com",
    "newschecker.in",
    "thip.media",
    "logicallyfacts.com",
}

ESTABLISHED_NEWS_DOMAINS = {
    "thehindu.com",
    "indianexpress.com",
    "ndtv.com",
    "timesofindia.indiatimes.com",
    "hindustantimes.com",
    "livemint.com",
    "economictimes.indiatimes.com",
    "business-standard.com",
    "indiatoday.in",
    "indiatvnews.com",
    "abplive.com",
    "wionews.com",
    "news18.com",
    "deccanherald.com",
    "scroll.in",
    "theprint.in",
    "bbc.com",
    "bbc.co.uk",
    "reuters.com",
    "apnews.com",
    "theguardian.com",
    "aljazeera.com",
    "npr.org",
    "pbs.org",
    "nytimes.com",
    "washingtonpost.com",
    "espn.com",
    "espncricinfo.com",
    "sportstar.thehindu.com",
    "nature.com",
    "science.org",
}

STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "have", "has", "had",
    "were", "was", "are", "is", "been", "being", "will", "would", "could",
    "should", "about", "into", "over", "after", "before", "under", "between",
    "through", "during", "while", "where", "which", "who", "whom", "whose",
    "what", "when", "why", "how", "all", "any", "both", "each", "more", "most",
    "other", "some", "such", "only", "own", "same", "than", "too", "very",
    "can", "just", "now", "breaking", "news", "report", "reports", "reported",
    "claim", "claims", "claimed", "exclusive", "secret", "shocking", "viral",
    "according", "official", "officials", "sources", "people", "today", "yesterday",
}

DEBUNK_WORDS = {
    "fake", "false", "hoax", "fabricated", "misleading", "debunked", "doctored",
    "morphed", "rumour", "rumor", "untrue", "baseless", "fact check", "fact-check",
    "altered", "satire", "not true", "misattributed", "no evidence",
}

WINNER_WORDS = ("won", "winner", "wins", "crowned", "lifts trophy", "clinches", "champion")
NEGATION_WORDS = ("not", "never", "neither", "false", "fake", "hoax", "no", "denied", "denies", "refuted")

_EVIDENCE_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_MAX_CACHE_ENTRIES = 100


def clear_evidence_cache() -> None:
    """Clear in-memory cached evidence verification results."""
    _EVIDENCE_CACHE.clear()


def _extract_domain(url_str: str) -> str:
    """Extract normalized lowercase domain without 'www.'."""
    try:
        host = (urllib.parse.urlsplit(url_str).hostname or "").lower().strip()
        if host.startswith("www."):
            host = host[4:]
        return host
    except Exception:
        return ""


def unwrap_search_redirect_url(raw_url: str) -> str:
    """
    Extract direct target article URL from Bing News RSS wrapper links
    (e.g., http://www.bing.com/news/apiclick.aspx?...&url=https%3A%2F%2F...)
    while ensuring the resulting URL is HTTP/HTTPS.
    """
    url = (raw_url or "").strip()
    if not url:
        return ""
    try:
        parsed = urllib.parse.urlsplit(url)
        host = (parsed.hostname or "").lower()
        if host.endswith("bing.com") and "apiclick" in parsed.path.lower():
            qs = urllib.parse.parse_qs(parsed.query)
            target_list = qs.get("url") or []
            if target_list and target_list[0].startswith(("http://", "https://")):
                return target_list[0].strip()
    except Exception:
        pass
    return url


def classify_source_tier(url: str, publisher: str = "") -> Dict[str, str]:
    """
    Classify source credibility tier conservatively using domain & publisher identity.
    Never upgrades unknown domains without domain verification.
    """
    domain = _extract_domain(url)
    pub_lower = (publisher or "").lower()

    if domain in OFFICIAL_EXACT_DOMAINS or any(domain.endswith(suf) for suf in OFFICIAL_DOMAIN_SUFFIXES):
        return {"tier": "official_primary", "label": "Official / Primary Source", "domain": domain}

    if domain in FACT_CHECK_DOMAINS or "fact check" in pub_lower or "alt news" in pub_lower or "boom" in pub_lower:
        return {"tier": "fact_checker", "label": "Fact-Checking Organization", "domain": domain}

    if domain in ESTABLISHED_NEWS_DOMAINS or any(
        d in pub_lower for d in ("reuters", "bbc", "the hindu", "indian express", "associated press", "npr", "guardian", "al jazeera", "ndtv", "times of india", "hindustan times", "abp news", "india tv", "wion")
    ):
        return {"tier": "established_independent", "label": "Established News Publisher", "domain": domain}

    return {"tier": "web_news", "label": "Indexed News Source", "domain": domain}


def extract_claim_profile(text: str, title: str = "") -> Dict[str, Any]:
    """
    Extract the core factual event, named entities, places/dates/organizations,
    claim intent, and targeted search queries from a submitted article or claim.
    """
    combined = f"{(title or '').strip()}\n{(text or '').strip()}".strip()
    clean_body = re.sub(r"\s+", " ", combined).strip()

    # Main sentence / primary claim (first non-trivial sentence, capped cleanly)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", combined) if len(s.strip()) >= 8]
    primary_claim = sentences[0] if sentences else clean_body[:240]
    if len(primary_claim) > 260:
        primary_claim = primary_claim[:257].rstrip() + "..."

    # Capitalized entities (names, shows, places, organizations)
    # Capture both multi-word proper phrases and acronyms (ISRO, RBI, WHO, FIFA)
    raw_entities = re.findall(
        r"\b(?:[A-Z][a-zA-Z0-9'&-]+(?:\s+(?:[A-Z][a-zA-Z0-9'&-]+|[A-Z]\b)){0,3}|[A-Z]{2,8})\b",
        combined,
    )
    ignored_caps = {
        "BREAKING", "URGENT", "EXCLUSIVE", "SHOCKING", "ALERT", "SHARE",
        "THE", "THIS", "THAT", "THESE", "THOSE", "WHEN", "WHERE", "WHAT",
        "WHO", "WHY", "HOW", "AFTER", "BEFORE", "DURING", "ACCORDING",
        "SECRET", "LEAKED", "REPORT", "FAKE", "REAL", "OFFICIAL", "NEWS",
        "NEW", "NOW", "JUST", "HERE", "THERE", "TODAY", "YESTERDAY",
    }
    entities: List[str] = []
    seen_ent = set()
    for ent in raw_entities:
        ent_clean = ent.strip(" -'\"")
        # Strip leading noise capitalized starter words like "The "
        ent_clean = re.sub(r"^(The|A|An|In|On|At|For|By)\s+", "", ent_clean).strip()
        if not ent_clean or ent_clean.upper() in ignored_caps or len(ent_clean) < 2:
            continue
        key = ent_clean.lower()
        if key not in seen_ent:
            seen_ent.add(key)
            entities.append(ent_clean)

    # Extract numbers, seasons, years, percentages
    numbers_dates = re.findall(
        r"\b(?:19\d{2}|20\d{2}|Season\s*\d+|S\d{1,2}|\d+(?:\.\d+)?%|\$\d[\d,.]*|₹\d[\d,.]*|\d+\s+(?:crore|lakh|million|billion))\b",
        combined,
        flags=re.IGNORECASE,
    )
    # Deduplicate numbers/dates preserving order
    dates_nums: List[str] = []
    for nd in numbers_dates:
        if nd.lower() not in {x.lower() for x in dates_nums}:
            dates_nums.append(nd)

    # Meaningful content keywords
    token_candidates = re.findall(r"[A-Za-z0-9]{3,}", clean_body.lower())
    keywords: List[str] = []
    seen_kw = set()
    for tok in token_candidates:
        if tok in STOPWORDS or tok.isdigit():
            continue
        if tok not in seen_kw:
            seen_kw.add(tok)
            keywords.append(tok)

    # Detect claim intent for specialized verification comparisons
    lower_claim = combined.lower()
    winner_match = re.search(
        r"^(.{2,60}?)\s+(?:has\s+won|have\s+won|won|wins|is\s+(?:the\s+)?winner\s+of|crowned\s+(?:winner\s+of)?)\s+(.{2,70})",
        primary_claim,
        flags=re.IGNORECASE,
    )
    if winner_match or any(w in lower_claim for w in WINNER_WORDS):
        intent = "winner_announcement"
    elif any(w in lower_claim for w in ("announced", "declared", "ordered", "approved", "banned", "confirmed", "launched")):
        intent = "official_statement"
    elif any(w in lower_claim for w in ("died", "passed away", "killed", "earthquake", "crash", "attack")):
        intent = "breaking_event"
    else:
        intent = "general_claim"

    claimed_subject = winner_match.group(1).strip(" .,:;") if winner_match else (entities[0] if entities else "")
    claimed_event = winner_match.group(2).strip(" .,:;") if winner_match else ""

    # Build concise, high-signal search queries (avoid generic hype words)
    queries: List[str] = []
    if intent == "winner_announcement" and claimed_event:
        event_clean = re.sub(r"[^A-Za-z0-9\s]", " ", claimed_event).strip()
        queries.append(f"{event_clean} winner official announcement")
        if claimed_subject:
            subj_clean = re.sub(r"[^A-Za-z0-9\s]", " ", claimed_subject).strip()
            queries.append(f"{subj_clean} {event_clean}".strip())
    if entities:
        top_ents = " ".join(entities[:4])
        extra_kws = [k for k in keywords if k not in top_ents.lower()][:4]
        q_ent = f"{top_ents} {' '.join(extra_kws)}".strip()
        if q_ent and q_ent not in queries:
            queries.append(q_ent)
    q_kw = " ".join(keywords[:8]).strip()
    if q_kw and q_kw not in queries:
        queries.append(q_kw)

    queries = [re.sub(r"\s+", " ", q).strip()[:120] for q in queries if q.strip()][:3]

    return {
        "primary_claim": primary_claim,
        "entities": entities[:10],
        "dates_and_numbers": dates_nums[:6],
        "keywords": keywords[:15],
        "intent": intent,
        "claimed_subject": claimed_subject,
        "claimed_event": claimed_event,
        "queries": queries or [clean_body[:80]],
    }


def _fetch_search_rss(feed_url: str, source_tag: str) -> List[Dict[str, Any]]:
    """Fetch RSS XML safely under strict SSRF validation, timeouts, and byte limits."""
    try:
        normalized_url, _, _ = validate_url_security(feed_url)
    except URLSecurityError:
        return []
    except Exception:
        return []

    headers = {
        "User-Agent": BROWSER_USER_AGENT,
        "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
    }
    try:
        resp = requests.get(normalized_url, headers=headers, timeout=SEARCH_TIMEOUT, stream=True, allow_redirects=True)
        if resp.status_code >= 400:
            return []
        chunks: List[bytes] = []
        total = 0
        for ch in resp.iter_content(chunk_size=16384):
            total += len(ch)
            if total > MAX_SEARCH_RSS_BYTES:
                resp.close()
                break
            chunks.append(ch)
        xml_text = b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")
        parsed = feedparser.parse(xml_text)
    except Exception:
        return []

    results: List[Dict[str, Any]] = []
    for entry in getattr(parsed, "entries", [])[:25]:
        raw_title = sanitize_text(entry.get("title", ""))
        raw_link = unwrap_search_redirect_url(entry.get("link", ""))
        if not raw_title or not raw_link.startswith(("http://", "https://")):
            continue

        # Identify actual publisher when provided by Google/Bing News RSS
        publisher = source_tag
        src_obj = entry.get("source")
        pub_domain_hint = ""
        if isinstance(src_obj, dict):
            publisher = sanitize_text(src_obj.get("title") or source_tag)
            pub_domain_hint = src_obj.get("href", "") or ""
        elif entry.get("news_source"):
            publisher = sanitize_text(str(entry.get("news_source")))

        # Google News often appends " - Publisher" to title; strip duplicate suffix cleanly
        if publisher and raw_title.endswith(f" - {publisher}"):
            raw_title = raw_title[: -len(f" - {publisher}")].strip()

        pub_str, pub_dt = parse_publication_date(entry)
        snippet = sanitize_text(entry.get("summary") or entry.get("description") or "")

        tier_url = pub_domain_hint if "news.google.com" in raw_link and pub_domain_hint else raw_link
        tier_info = classify_source_tier(tier_url, publisher)

        results.append({
            "headline": raw_title,
            "publisher": publisher or tier_info["domain"] or "News Publisher",
            "published": pub_str or "Publication date unavailable",
            "published_dt": pub_dt,
            "url": raw_link,
            "canonical_url": canonicalize_article_url(raw_link),
            "publisher_domain": tier_info["domain"],
            "snippet": snippet,
            "extracted_body": "",
            "content_source": "snippet_only",
            "source_tier": tier_info["tier"],
            "source_tier_label": tier_info["label"],
            "origin": source_tag,
        })
    return results


def _score_relevance(article: Dict[str, Any], claim_profile: Dict[str, Any]) -> float:
    """Compute grounded lexical overlap between retrieved item and claim profile."""
    haystack = f"{article.get('headline', '')} {article.get('snippet', '')} {article.get('extracted_body', '')}".lower()
    if not haystack.strip():
        return 0.0

    score = 0.0
    matched_tokens = 0

    for ent in claim_profile.get("entities", []):
        ent_l = ent.lower()
        if len(ent_l) >= 3 and ent_l in haystack:
            score += 2.5
            matched_tokens += 1

    # Check event specifically (important for winner/result claims)
    ev = (claim_profile.get("claimed_event") or "").lower()
    if ev and any(tok in haystack for tok in re.findall(r"[a-z0-9]{3,}", ev) if tok not in STOPWORDS):
        score += 2.0

    kws = claim_profile.get("keywords", [])
    kw_hits = sum(1 for kw in kws if kw in haystack)
    matched_tokens += kw_hits
    score += kw_hits * 1.0

    if matched_tokens == 0:
        return 0.0

    # Slight boost for established/official/fact-checker tiers (never overrides relevance)
    tier = article.get("source_tier", "web_news")
    if tier in ("official_primary", "fact_checker"):
        score += 1.2
    elif tier == "established_independent":
        score += 0.6

    return round(score, 2)


def _jaccard_tokens(a: str, b: str) -> float:
    ta = {t for t in re.findall(r"[a-z0-9]{3,}", a.lower()) if t not in STOPWORDS}
    tb = {t for t in re.findall(r"[a-z0-9]{3,}", b.lower()) if t not in STOPWORDS}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _mark_syndication_clusters(articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Detect syndicated copies / near-identical headlines or leads across publishers
    so repeated wire stories are NOT counted as independent confirmations.
    """
    for art in articles:
        art.pop("syndication_cluster", None)
        art["is_syndicated_duplicate"] = False

    cluster_id = 0
    for i, art in enumerate(articles):
        if "syndication_cluster" in art:
            continue
        cluster_id += 1
        art["syndication_cluster"] = cluster_id
        art["is_syndicated_duplicate"] = False
        title_i = art.get("headline", "")
        lead_i = (art.get("extracted_body") or art.get("snippet") or "")[:180]
        for j in range(i + 1, len(articles)):
            if "syndication_cluster" in articles[j]:
                continue
            title_j = articles[j].get("headline", "")
            lead_j = (articles[j].get("extracted_body") or articles[j].get("snippet") or "")[:180]
            if _jaccard_tokens(title_i, title_j) >= 0.72 or (lead_i and lead_j and _jaccard_tokens(lead_i, lead_j) >= 0.78):
                articles[j]["syndication_cluster"] = cluster_id
                articles[j]["is_syndicated_duplicate"] = True
    return articles


def retrieve_evidence_sources(
    claim_profile: Dict[str, Any],
    original_url: str = "",
    local_rss_articles: Optional[List[Dict[str, Any]]] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """
    Query multiple free HTTPS news and fact-checking sources in parallel,
    unwrap target URLs, extract full article text for top candidates, and
    group syndicated duplicates.
    """
    cache_key = hashlib.sha256(
        f"{claim_profile.get('primary_claim', '')}|{'|'.join(claim_profile.get('queries', []))}".encode("utf-8")
    ).hexdigest()[:20]

    now = time.time()
    if use_cache and cache_key in _EVIDENCE_CACHE:
        cached_ts, cached_val = _EVIDENCE_CACHE[cache_key]
        if now - cached_ts <= EVIDENCE_CACHE_TTL_SECONDS:
            out_cached = dict(cached_val)
            out_cached["from_cache"] = True
            return out_cached

    queries = claim_profile.get("queries", [])
    primary_q = queries[0] if queries else claim_profile.get("primary_claim", "")[:80]
    secondary_q = queries[1] if len(queries) > 1 else ""

    search_urls: List[Tuple[str, str]] = []
    if primary_q:
        enc_q = urllib.parse.quote_plus(primary_q)
        search_urls.append((f"https://www.bing.com/news/search?q={enc_q}&format=rss", "Bing News"))
        search_urls.append((f"https://news.google.com/rss/search?q={enc_q}&hl=en-IN&gl=IN&ceid=IN:en", "Google News (India)"))
        search_urls.append((f"https://news.google.com/rss/search?q={enc_q}&hl=en-US&gl=US&ceid=US:en", "Google News (Intl)"))

    if secondary_q and secondary_q != primary_q:
        enc_q2 = urllib.parse.quote_plus(secondary_q)
        search_urls.append((f"https://www.bing.com/news/search?q={enc_q2}&format=rss", "Bing News"))
        search_urls.append((f"https://news.google.com/rss/search?q={enc_q2}&hl=en-IN&gl=IN&ceid=IN:en", "Google News (India)"))

    # Targeted fact-check & official query via Bing News RSS (returns extractable URLs)
    ent_q = " ".join(claim_profile.get("entities", [])[:3] or claim_profile.get("keywords", [])[:4]).strip()
    if ent_q:
        fc_q = urllib.parse.quote_plus(f"{ent_q} fact check OR official")
        search_urls.append((f"https://www.bing.com/news/search?q={fc_q}&format=rss", "Fact-Check / Official Search"))

    # Add curated IFCN RSS feeds
    for fc in FACT_CHECK_RSS_FEEDS:
        search_urls.append((fc["url"], fc["publisher"]))

    raw_candidates: List[Dict[str, Any]] = []
    source_errors = 0

    with ThreadPoolExecutor(max_workers=6) as pool:
        future_map = {pool.submit(_fetch_search_rss, url, tag): tag for url, tag in search_urls}
        for fut in as_completed(future_map):
            try:
                items = fut.result()
                raw_candidates.extend(items)
            except Exception:
                source_errors += 1

    # Optionally include matching cached TruthLens RSS feed items
    if local_rss_articles:
        for loc in local_rss_articles[:150]:
            u = loc.get("url", "")
            if not u:
                continue
            tier_info = classify_source_tier(u, loc.get("publisher", loc.get("source", "")))
            raw_candidates.append({
                "headline": loc.get("title", ""),
                "publisher": loc.get("publisher", loc.get("source", "TruthLens Feed")),
                "published": loc.get("published", "Publication date unavailable"),
                "published_dt": loc.get("published_dt"),
                "url": u,
                "canonical_url": canonicalize_article_url(u),
                "publisher_domain": tier_info["domain"],
                "snippet": loc.get("description", ""),
                "extracted_body": "",
                "content_source": "snippet_only",
                "source_tier": tier_info["tier"],
                "source_tier_label": tier_info["label"],
                "origin": "TruthLens Curated RSS",
            })

    # Deduplicate by canonical URL & exclude the exact submitted URL if present
    orig_canon = canonicalize_article_url(original_url) if original_url else ""
    deduped: Dict[str, Dict[str, Any]] = {}
    for cand in raw_candidates:
        c_url = cand.get("canonical_url", "")
        if not c_url or (orig_canon and c_url == orig_canon):
            continue
        score = _score_relevance(cand, claim_profile)
        if score < 2.0:
            continue
        cand["relevance_score"] = score
        if c_url not in deduped or cand["relevance_score"] > deduped[c_url]["relevance_score"]:
            deduped[c_url] = cand

    ranked = sorted(deduped.values(), key=lambda x: x["relevance_score"], reverse=True)[:12]

    # Fetch full article text for top extractable non-Google-News-wrapper candidates
    extract_targets = [
        art for art in ranked
        if "news.google.com/rss/articles" not in art.get("url", "")
    ][:MAX_CANDIDATE_EXTRACTIONS]

    if extract_targets:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {pool.submit(extract_news_from_url, art["url"], True): art for art in extract_targets}
            for fut in as_completed(futs):
                art = futs[fut]
                try:
                    ext = fut.result()
                    if ext.get("success") and ext.get("body"):
                        art["extracted_body"] = ext["body"][:4000]
                        art["content_source"] = "full_article"
                        art["relevance_score"] = _score_relevance(art, claim_profile)
                except Exception:
                    pass

    # Re-sort after full-article enrichment and mark syndicated clusters
    ranked = sorted(ranked, key=lambda x: x["relevance_score"], reverse=True)[:8]
    ranked = _mark_syndication_clusters(ranked)

    # Summarize concise grounded evidence per retrieved article (never fabricate)
    for art in ranked:
        body_or_snip = art.get("extracted_body") or art.get("snippet") or ""
        art["evidence_summary"] = _build_grounded_summary(body_or_snip, claim_profile)

    payload = {
        "articles": ranked,
        "queried_sources": len(search_urls),
        "failed_sources": source_errors,
        "from_cache": False,
        "retrieved_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
    }

    if use_cache and ranked:
        if len(_EVIDENCE_CACHE) >= _MAX_CACHE_ENTRIES:
            oldest = next(iter(_EVIDENCE_CACHE))
            _EVIDENCE_CACHE.pop(oldest, None)
        _EVIDENCE_CACHE[cache_key] = (now, payload)

    return payload


def _build_grounded_summary(text: str, claim_profile: Dict[str, Any]) -> str:
    """Select the 1-2 most claim-relevant sentences strictly from retrieved content."""
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return "Summary not available from retrieved source."
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if len(s.strip()) > 20]
    if not sents:
        return clean[:280] + ("..." if len(clean) > 280 else "")

    kws = set(claim_profile.get("keywords", [])) | {e.lower() for e in claim_profile.get("entities", [])}
    scored = []
    for idx, s in enumerate(sents[:12]):
        s_low = s.lower()
        hits = sum(1 for k in kws if k in s_low)
        scored.append((hits, -idx, s))
    scored.sort(reverse=True)
    chosen = [scored[0][2]]
    if len(scored) > 1 and scored[1][0] > 0:
        chosen.append(scored[1][2])
    summary = " ".join(chosen)
    return summary[:360] + ("..." if len(summary) > 360 else "")


def analyze_claim_vs_evidence(
    claim_profile: Dict[str, Any],
    retrieval_payload: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compare the submitted claim against retrieved real articles strictly without
    hallucinating outcomes, and assign one of the 5 verification statuses.
    """
    articles = retrieval_payload.get("articles", [])
    primary_claim = claim_profile.get("primary_claim", "")
    intent = claim_profile.get("intent", "general_claim")
    claimed_subject = (claim_profile.get("claimed_subject") or "").strip()
    claimed_event = (claim_profile.get("claimed_event") or "").strip()

    if not articles:
        return {
            "status": STATUS_NO_REPORTS,
            "status_tone": "neutral",
            "submitted_claim": primary_claim,
            "what_sources_report": [],
            "confirmed_details": [],
            "contradictory_details": [],
            "unknown_details": [
                "No matching articles were found across the searched news and fact-checking feeds for this claim.",
                "Lack of matching RSS results does not prove the claim is true or false; older or localized stories may not appear in recent feeds.",
            ],
            "independent_source_count": 0,
            "syndicated_cluster_count": 0,
            "official_source_count": 0,
            "fact_checker_count": 0,
            "full_extracted_count": 0,
        }

    confirmed_details: List[str] = []
    contradictory_details: List[str] = []
    unknown_details: List[str] = []
    reported_points: List[str] = []

    supporting_clusters = set()
    contradicting_clusters = set()
    official_found = False
    official_supporting = False

    event_tokens = [
        t for t in re.findall(r"[a-z0-9]{3,}", claimed_event.lower())
        if t not in STOPWORDS
    ]
    subj_tokens = [
        t for t in re.findall(r"[a-z0-9]{2,}", claimed_subject.lower())
        if t not in STOPWORDS
    ]

    for art in articles:
        pub = art.get("publisher", "Publisher")
        headline = art.get("headline", "")
        body = f"{headline}. {art.get('extracted_body') or art.get('snippet') or ''}".strip()
        body_low = body.lower()
        cluster_id = art.get("syndication_cluster")
        tier = art.get("source_tier", "web_news")
        is_reputable = tier in ("official_primary", "fact_checker", "established_independent")

        if tier == "official_primary":
            official_found = True

        reported_points.append(f"**{pub}** ({art.get('source_tier_label')}): {art.get('evidence_summary') or headline}")

        # 1. Fact-checker / debunk detection
        has_debunk = any(dw in body_low for dw in DEBUNK_WORDS)
        if tier == "fact_checker" or has_debunk:
            # Check if sentence discusses the claim entities/keywords
            if any(k in body_low for k in claim_profile.get("keywords", [])[:5]):
                contradictory_details.append(
                    f"{pub} flags related claims as false, misleading, or debunked: \"{headline}\"."
                )
                if cluster_id is not None:
                    contradicting_clusters.add(cluster_id)
                continue

        # 2. Winner / result claim specific verification
        if intent == "winner_announcement":
            # Look for explicit winner sentences in headline/body
            winner_sents = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", body)
                if any(w in s.lower() for w in WINNER_WORDS)
            ]
            # Filter out "set to crown winner", "who will win", "yet to be announced"
            pending_markers = ("set to crown", "yet to", "will be announced", "grand finale", "ahead of finale", "speculation", "rumor", "rumour")
            confirmed_winner_sents = [
                s for s in winner_sents
                if not any(pm in s.lower() for pm in pending_markers)
            ]
            pending_winner_sents = [
                s for s in winner_sents
                if any(pm in s.lower() for pm in pending_markers)
            ]

            event_present = bool(event_tokens and any(t in body_low for t in event_tokens))
            if event_present:
                ev_label = claimed_event or "this event"
                if f"Sources confirm the event ({ev_label}) exists in recent news coverage." not in confirmed_details:
                    confirmed_details.append(f"Sources confirm the event ({ev_label}) exists in recent news coverage.")

            if confirmed_winner_sents and subj_tokens:
                # Check if claimed_subject appears in the actual winner sentence
                subj_in_win = any(
                    all(st_tok in ws.lower() for st_tok in subj_tokens)
                    for ws in confirmed_winner_sents
                )
                if subj_in_win:
                    if is_reputable and cluster_id is not None:
                        supporting_clusters.add(cluster_id)
                        if tier == "official_primary":
                            official_supporting = True
                    confirmed_details.append(f"{pub} states: \"{confirmed_winner_sents[0][:220]}\"")
                else:
                    # Article names a different confirmed winner!
                    contradictory_details.append(
                        f"{pub} reports a different outcome (does not name '{claimed_subject}' as winner): \"{confirmed_winner_sents[0][:220]}\""
                    )
                    if is_reputable and cluster_id is not None:
                        contradicting_clusters.add(cluster_id)
            elif pending_winner_sents:
                unknown_details.append(
                    f"{pub} indicates no finalized winner announcement yet: \"{pending_winner_sents[0][:200]}\""
                )
            continue

        # 3. General factual / event / official statement verification
        ent_hits = sum(1 for e in claim_profile.get("entities", []) if e.lower() in body_low)
        kw_hits = sum(1 for k in claim_profile.get("keywords", []) if k in body_low)
        neg_hits = sum(1 for nw in NEGATION_WORDS if re.search(rf"\b{re.escape(nw)}\b", body_low))

        # Heuristic contradiction if source explicitly says false/denied/not true near entities
        if has_debunk or (neg_hits >= 2 and ent_hits >= 1 and any(w in body_low for w in ("denied", "refuted", "clarified", "fake", "false", "no such"))):
            contradictory_details.append(f"{pub} reports denial or contradiction: \"{headline}\".")
            if is_reputable and cluster_id is not None:
                contradicting_clusters.add(cluster_id)
        elif ent_hits >= 1 and kw_hits >= 3 and art.get("content_source") == "full_article":
            if is_reputable and cluster_id is not None:
                supporting_clusters.add(cluster_id)
                if tier == "official_primary":
                    official_supporting = True
            confirmed_details.append(f"{pub} independently covers key entities/terms in \"{headline}\".")

    # Deduplicate lists preserving order
    confirmed_details = list(dict.fromkeys(confirmed_details))[:5]
    contradictory_details = list(dict.fromkeys(contradictory_details))[:5]
    unknown_details = list(dict.fromkeys(unknown_details))[:5]
    reported_points = reported_points[:6]

    full_extracted_count = sum(1 for a in articles if a.get("content_source") == "full_article")
    if full_extracted_count == 0:
        unknown_details.append("Full article bodies could not be extracted from the retrieved links (snippet-level comparison only).")
    elif full_extracted_count < len(articles):
        unknown_details.append(f"Full article text was extracted for {full_extracted_count} of {len(articles)} retrieved articles; remaining links are snippet-only.")
    if intent == "winner_announcement" and not claim_profile.get("dates_and_numbers"):
        unknown_details.append("The submitted claim did not specify a season or year; verify which edition applies.")
    if not official_found:
        unknown_details.append("No direct official primary domain (.gov / official organizer release) was retrieved in this search.")
    if intent == "winner_announcement" and not supporting_clusters and not contradicting_clusters:
        unknown_details.insert(0, "Available evidence does not establish or confirm an official winner announcement.")
    if not contradictory_details and not supporting_clusters:
        unknown_details.append("Related coverage exists, but independent sources neither clearly confirm nor explicitly refute every detail of the submitted claim.")

    distinct_clusters = len({a.get("syndication_cluster") for a in articles if a.get("syndication_cluster") is not None})
    ind_reputable_clusters = len({
        a.get("syndication_cluster")
        for a in articles
        if a.get("source_tier") in ("official_primary", "fact_checker", "established_independent")
    })
    official_count = sum(1 for a in articles if a.get("source_tier") == "official_primary")
    fact_checker_count = sum(1 for a in articles if a.get("source_tier") == "fact_checker")

    # Status assignment following strict non-inflation & disagreement rules
    if contradicting_clusters and supporting_clusters:
        status = STATUS_CONFLICTING
        tone = "warning"
    elif contradicting_clusters:
        status = STATUS_CONFLICTING
        tone = "danger"
    elif official_supporting:
        status = STATUS_OFFICIAL_FOUND
        tone = "success"
    elif len(supporting_clusters) >= 2:
        status = STATUS_MULTIPLE_SUPPORT
        tone = "success"
    else:
        status = STATUS_INSUFFICIENT
        tone = "warning"

    return {
        "status": status,
        "status_tone": tone,
        "submitted_claim": primary_claim,
        "what_sources_report": reported_points,
        "confirmed_details": confirmed_details,
        "contradictory_details": contradictory_details,
        "unknown_details": list(dict.fromkeys(unknown_details))[:5],
        "independent_source_count": ind_reputable_clusters,
        "syndicated_cluster_count": distinct_clusters,
        "official_source_count": official_count,
        "fact_checker_count": fact_checker_count,
        "full_extracted_count": full_extracted_count,
    }


def run_evidence_verification(
    article_text: str,
    title: str = "",
    original_url: str = "",
    local_rss_articles: Optional[List[Dict[str, Any]]] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """
    Full modular pipeline for Real News Discovery & Evidence-Based Verification:
    1. Extract factual claims, entities, intent, and search queries.
    2. Retrieve reliable news & fact-checking articles securely.
    3. Compare submitted claim vs retrieved evidence.
    """
    claim_profile = extract_claim_profile(article_text, title=title)
    retrieval = retrieve_evidence_sources(
        claim_profile,
        original_url=original_url,
        local_rss_articles=local_rss_articles,
        use_cache=use_cache,
    )
    comparison = analyze_claim_vs_evidence(claim_profile, retrieval)
    return {
        "claim_profile": claim_profile,
        "retrieval": retrieval,
        "comparison": comparison,
    }
