import time
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import url_extractor
orig_func = url_extractor.extract_news_from_url

def my_mock(url, **kwargs):
    print(">>> MY_MOCK CALLED WITH URL:", url, flush=True)
    return {
        "success": True,
        "title": "Mock Title",
        "url": url,
        "combined_text": "Scientists discover new renewable energy method that triples solar panel efficiency under direct sunlight.",
        "word_count": 14,
        "domain": "example.com",
        "status_code": 200,
    }

url_extractor.extract_news_from_url = my_mock

print("Testing direct call to mocked url_extractor...", flush=True)
res = url_extractor.extract_news_from_url("https://example.com/test")
print("Direct call result:", res["success"], flush=True)

from streamlit.testing.v1 import AppTest

print("Creating AppTest...", flush=True)
at = AppTest.from_file(os.path.join(ROOT_DIR, "pages", "home.py"), default_timeout=30)
article = {
    "id": "test_1",
    "title": "Test Title",
    "url": "https://example.com/test",
    "publisher": "Test Pub",
    "published": "20 Nov 2026",
    "region": "India",
}
at.session_state["pending_news_analysis"] = article
print("Running at.run()...", flush=True)
t0 = time.perf_counter()
at.run()
print(f"at.run() completed in {time.perf_counter()-t0:.2f}s", flush=True)
print("Exceptions:", at.exception)
