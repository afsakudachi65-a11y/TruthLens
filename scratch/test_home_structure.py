import os
import sys

with open("pages/home.py", "r", encoding="utf-8") as f:
    home_code = f.read()

# Verify key anchors
print("Found 3B:", "3B. AUTOMATIC PROCESSING OF PENDING LATEST NEWS ARTICLE" in home_code)
print("Found sec_active_analysis_title:", "sec_active_analysis_title" in home_code)
print("Found btn_clear_feed_success:", "btn_clear_feed_success" in home_code)
print("Found header_analyse_news:", "header_analyse_news" in home_code)
