import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import news_sources

for f in news_sources.NEWS_FEEDS:
    print(f"{f['id']:24} | {f['region']:13} | {f['category']:22} | {f['publisher']}")
