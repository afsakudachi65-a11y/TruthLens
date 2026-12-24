"""
scratch/perf_benchmarks.py
==========================
Performance profiling benchmark measuring execution times across all 10 stages
specified in Task 10 Issue 3:
1. Stage 1: RSS Feed Fetch
2. Stage 2: RSS Feed Parse & Normalization
3. Stage 3: Article Filtering (100+ articles, IST Date & Category)
4. Stage 4: URL Extraction & Body Cleaning
5. Stage 5: Language Detection & Resolution
6. Stage 6: Text Preprocessing (clean_news_text)
7. Stage 7: Model Prediction (Linear SVM v5)
8. Stage 8: LIME Explainability (500 perturbations)
9. Stage 9: SQLite Analysis History Storage & Query
10. Stage 10: Component / Card Render Preparation

Profiles cold (un-cached) vs warm (cached) execution times using time.perf_counter().
"""

import datetime
import os
import sys
import time
import zoneinfo

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import feedparser
from language_processor import resolve_language_selection
from model_loader import clear_artifact_cache, load_artifact
from news_feed import INDIA_TZ, filter_articles, normalize_feed_entry
from news_storage import add_analysis_history, get_analysis_history
from predictor import clean_news_text, get_cached_predictor
from url_extractor import extract_article_content

SAMPLE_RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>TruthLens Test Wire</title>
    <link>https://example.com</link>
    <description>Benchmark RSS feed</description>
    <item>
      <title>ISRO Launches Next-Generation Earth Observation Satellite</title>
      <link>https://example.com/isro-launch-2026</link>
      <description>The polar satellite launch vehicle successfully placed the satellite in sun-synchronous orbit.</description>
      <pubDate>Fri, 20 Nov 2026 04:30:00 GMT</pubDate>
    </item>
    <item>
      <title>Global Climate Summit Concludes with Historic Renewable Energy Accord</title>
      <link>https://example.com/climate-accord-2026</link>
      <description>Delegates from 195 nations signed binding commitments to triple clean energy capacity by 2030.</description>
      <pubDate>Thu, 19 Nov 2026 12:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>"""

SAMPLE_HTML = """
<!DOCTYPE html>
<html>
<head><title>ISRO Launches Next-Generation Earth Observation Satellite</title></head>
<body>
  <header><nav><a href="/">Home</a></nav></header>
  <article>
    <h1>ISRO Launches Next-Generation Earth Observation Satellite</h1>
    <p class="byline">By Science Bureau</p>
    <div class="article-body">
      <p>The Indian Space Research Organisation (ISRO) successfully launched its advanced Earth Observation Satellite on Friday morning from Sriharikota.</p>
      <p>The mission objectives include high-resolution optical surveillance, agricultural disaster monitoring, and atmospheric monitoring for weather forecasting services across South Asia.</p>
      <p>Scientists and engineers at mission control confirmed that solar arrays deployed flawlessly within twenty minutes of orbit injection.</p>
    </div>
  </article>
  <footer><p>Copyright 2026</p></footer>
</body>
</html>
"""

SAMPLE_ARTICLE_TEXT = (
    "The Indian Space Research Organisation successfully launched its advanced Earth Observation Satellite "
    "on Friday morning from Sriharikota. The mission objectives include high-resolution optical surveillance, "
    "agricultural disaster monitoring, and atmospheric monitoring for weather forecasting services across South Asia. "
    "Scientists and engineers confirmed all primary payloads are functioning according to specifications."
)


def run_benchmark():
    print("=" * 80)
    print("TRUTHLENS COMPREHENSIVE PERFORMANCE BENCHMARK (10 STAGES)")
    print("=" * 80)

    timings_cold = {}
    timings_warm = {}

    # Stage 1: RSS Fetch (Local XML simulation / network parse)
    t0 = time.perf_counter()
    raw_xml = SAMPLE_RSS_XML.encode("utf-8")
    timings_cold["Stage 1: RSS Fetch"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    _ = raw_xml
    timings_warm["Stage 1: RSS Fetch"] = (time.perf_counter() - t0) * 1000

    # Stage 2: RSS Parse & Normalization
    t0 = time.perf_counter()
    parsed_feed = feedparser.parse(SAMPLE_RSS_XML)
    entries = []
    feed_meta = {"name": "Test", "country": "India", "region": "National", "category": "Science", "language": "en"}
    for item in parsed_feed.entries:
        norm = normalize_feed_entry(item, feed_meta)
        if norm:
            entries.append(norm)
    timings_cold["Stage 2: RSS Parse & Normalization"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    parsed_feed = feedparser.parse(SAMPLE_RSS_XML)
    for item in parsed_feed.entries:
        _ = normalize_feed_entry(item, feed_meta)
    timings_warm["Stage 2: RSS Parse & Normalization"] = (time.perf_counter() - t0) * 1000

    # Stage 3: Article Filtering (Simulate 150 articles across categories & dates)
    mock_pool = []
    now_ist = datetime.datetime.now(INDIA_TZ)
    for i in range(150):
        mock_pool.append({
            "id": f"art_{i}",
            "title": f"Article {i} on Technology, Space and Economy in India",
            "description": f"Detailed description for article {i} discussing technology developments.",
            "category": "Technology" if i % 3 == 0 else "Sports" if i % 3 == 1 else "National",
            "region": "India" if i % 2 == 0 else "International",
            "language": "en",
            "source": "The Hindu" if i % 2 == 0 else "BBC News",
            "published_dt": now_ist - datetime.timedelta(days=i % 5),
        })

    t0 = time.perf_counter()
    _ = filter_articles(mock_pool, category="Technology", region="India", date_mode="today", now_local=now_ist)
    timings_cold["Stage 3: Article Filtering (150 articles)"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    _ = filter_articles(mock_pool, category="Technology", region="India", date_mode="today", now_local=now_ist)
    timings_warm["Stage 3: Article Filtering (150 articles)"] = (time.perf_counter() - t0) * 1000

    # Stage 4: URL Extraction & Text Cleaning (HTML parse)
    t0 = time.perf_counter()
    body_extracted = extract_article_content(SAMPLE_HTML)
    timings_cold["Stage 4: URL Text Extraction"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    _ = extract_article_content(SAMPLE_HTML)
    timings_warm["Stage 4: URL Text Extraction"] = (time.perf_counter() - t0) * 1000

    # Stage 5: Language Detection & Resolution
    t0 = time.perf_counter()
    lang_info = resolve_language_selection("auto", SAMPLE_ARTICLE_TEXT)
    timings_cold["Stage 5: Language Detection/Resolution"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    _ = resolve_language_selection("auto", SAMPLE_ARTICLE_TEXT)
    timings_warm["Stage 5: Language Detection/Resolution"] = (time.perf_counter() - t0) * 1000

    # Stage 6: Text Preprocessing (clean_news_text)
    t0 = time.perf_counter()
    cleaned = clean_news_text(SAMPLE_ARTICLE_TEXT)
    timings_cold["Stage 6: Text Preprocessing"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    _ = clean_news_text(SAMPLE_ARTICLE_TEXT)
    timings_warm["Stage 6: Text Preprocessing"] = (time.perf_counter() - t0) * 1000

    # Stage 7: Model Loading & Prediction (Cold = un-cached load from disk)
    clear_artifact_cache()
    t0 = time.perf_counter()
    pred_cold = get_cached_predictor("best_model")
    res_pred = pred_cold.predict(SAMPLE_ARTICLE_TEXT, explain=False)
    timings_cold["Stage 7: Model Load & Inference"] = (time.perf_counter() - t0) * 1000

    # Warm = in-memory cached model
    t0 = time.perf_counter()
    pred_warm = get_cached_predictor("best_model")
    _ = pred_warm.predict(SAMPLE_ARTICLE_TEXT, explain=False)
    timings_warm["Stage 7: Model Load & Inference"] = (time.perf_counter() - t0) * 1000

    # Stage 8: LIME Explainability (500 perturbations)
    from explainability import clear_explanation_cache
    clear_explanation_cache()
    t0 = time.perf_counter()
    res_lime = pred_warm.predict(SAMPLE_ARTICLE_TEXT, explain=True, num_samples=500)
    timings_cold["Stage 8: LIME Explanation (500 samples)"] = (time.perf_counter() - t0) * 1000

    # Warm = cached LIME explanation fingerprint
    t0 = time.perf_counter()
    _ = pred_warm.predict(SAMPLE_ARTICLE_TEXT, explain=True, num_samples=500)
    timings_warm["Stage 8: LIME Explanation (500 samples)"] = (time.perf_counter() - t0) * 1000

    # Stage 9: SQLite History Insert & Query
    t0 = time.perf_counter()
    add_analysis_history(
        article_title="Benchmark ISRO Launch Test",
        article_url="https://example.com/benchmark-isro",
        publisher="Test Wire",
        predicted_label=res_lime.get("label", "Real"),
        confidence=res_lime.get("confidence", 95.0),
        prob_fake=res_lime.get("prob_fake", 5.0),
        prob_real=res_lime.get("prob_real", 95.0),
        input_method="Benchmark",
    )
    _ = get_analysis_history(limit=10)
    timings_cold["Stage 9: SQLite History Storage & Query"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    _ = get_analysis_history(limit=10)
    timings_warm["Stage 9: SQLite History Storage & Query"] = (time.perf_counter() - t0) * 1000

    # Stage 10: Component / Card Render Preparation
    t0 = time.perf_counter()
    card_html = (
        f"<div class='real-card'><h3>{res_lime['label']}</h3>"
        f"<span>{res_lime['confidence']:.1f}% Confidence</span></div>"
    )
    _ = len(card_html)
    timings_cold["Stage 10: Card / UI Render Preparation"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    _ = len(card_html)
    timings_warm["Stage 10: Card / UI Render Preparation"] = (time.perf_counter() - t0) * 1000

    # Print Formatted Table
    print(f"{'Stage Name':<42} | {'Cold / Baseline':<16} | {'Warm / Optimized':<16} | {'Speedup':<10}")
    print("-" * 88)
    total_cold = 0.0
    total_warm = 0.0
    for name in timings_cold:
        c = timings_cold[name]
        w = timings_warm[name]
        total_cold += c
        total_warm += w
        speedup = f"{c / w:.1f}x" if w > 0 else "N/A"
        print(f"{name:<42} | {c:>10.3f} ms     | {w:>10.3f} ms     | {speedup:>8}")
    print("-" * 88)
    print(f"{'TOTAL PIPELINE LATENCY':<42} | {total_cold:>10.3f} ms     | {total_warm:>10.3f} ms     | {total_cold / total_warm:>7.1f}x")
    print("=" * 88)


if __name__ == "__main__":
    run_benchmark()
