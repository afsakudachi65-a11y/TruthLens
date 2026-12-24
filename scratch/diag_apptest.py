import time
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from unittest.mock import patch
from streamlit.testing.v1 import AppTest

print("1. Importing done, setting up patch...", flush=True)
mock_extraction = {
    "success": True,
    "title": "Test Title",
    "url": "https://example.com/test",
    "combined_text": "Scientists discover new renewable energy method that triples solar panel efficiency under direct sunlight.",
    "word_count": 14,
    "domain": "example.com",
    "status_code": 200,
}

article = {
    "id": "test_1",
    "title": "Test Title",
    "url": "https://example.com/test",
    "publisher": "Test Pub",
    "published": "20 Nov 2026",
    "region": "India",
}

t0 = time.perf_counter()
with patch("url_extractor.extract_news_from_url", return_value=mock_extraction):
    print("2. Creating AppTest...", flush=True)
    at = AppTest.from_file(os.path.join(ROOT_DIR, "pages", "home.py"), default_timeout=30)
    print(f"   Created in {time.perf_counter()-t0:.2f}s", flush=True)
    at.session_state["pending_news_analysis"] = article
    print("3. Running at.run()...", flush=True)
    t1 = time.perf_counter()
    at.run()
    print(f"   at.run() finished in {time.perf_counter()-t1:.2f}s", flush=True)
    print("   Exceptions:", at.exception)
    print("   Session state keys:", list(at.session_state.keys()))
