import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import translations

for lang in ["en", "hi", "kn", "mr"]:
    keys = list(translations.TRANSLATIONS[lang].keys())
    print(lang, "last 3 keys:", keys[-3:])
