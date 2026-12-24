"""
scratch/diagnose_filters.py
Audit script to test live RSS feed category, date, and region filtering.
"""
import datetime
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import news_sources
import news_feed

def run_audit():
    print("--- 1. Testing RSS Sources & Categories ---")
    sources = news_sources.get_all_feeds()
    print(f"Total enabled feeds: {len(sources)}")
    cat_counts = {}
    for s in sources:
        c = s.get("category", "Unknown")
        cat_counts[c] = cat_counts.get(c, 0) + 1
    for c, cnt in sorted(cat_counts.items()):
        print(f"  {c}: {cnt} feeds")

    print("\n--- 2. Fetching entries (3 per feed) ---")
    articles = news_feed.fetch_all_configured_feeds(sources, max_entries_per_feed=3)
    print(f"Total aggregated articles: {len(articles)}")

    article_cats = {}
    for a in articles:
        c = a.get("category", "Unknown")
        article_cats[c] = article_cats.get(c, 0) + 1
    for c, cnt in sorted(article_cats.items()):
        print(f"  Article Category '{c}': {cnt} articles")

    print("\n--- 3. Testing Category Filter Matching ---")
    test_categories = [
        "All", "National", "International", "World", "Politics", "Politics & Governance",
        "Sports", "Technology", "Technology & Science", "Business", "Business & Economy",
        "Education", "Health", "Science", "Entertainment", "Environment"
    ]
    for cat in test_categories:
        res = news_feed.filter_articles(articles, category=cat)
        print(f"  Filter Category '{cat}' matched: {len(res)} articles")

    print("\n--- 4. Testing Date Filter Matching ---")
    date_modes = ["all", "today", "yesterday", "this_week", "this_month"]
    for dm in date_modes:
        res = news_feed.filter_articles(articles, date_mode=dm)
        print(f"  Date Mode '{dm}' matched: {len(res)} articles")

    print("\n--- 5. Testing Region Filter Matching ---")
    for reg in ["All", "India", "International"]:
        res = news_feed.filter_articles(articles, region=reg)
        print(f"  Region '{reg}' matched: {len(res)} articles")

if __name__ == "__main__":
    run_audit()
