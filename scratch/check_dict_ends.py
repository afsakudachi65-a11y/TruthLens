with open("translations.py", "r", encoding="utf-8") as f:
    text = f.read()

import re
patterns = ['"hi": {', '"kn": {', '"mr": {', '\n}\n\nUI_LANGUAGES']
for p in patterns:
    idx = text.find(p)
    print(f"Pattern {p}: at index {idx}")
    print("Preceding text:")
    print(text[idx-120:idx])
    print("="*40)
