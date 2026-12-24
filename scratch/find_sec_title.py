with open("translations.py", "r", encoding="utf-8") as f:
    text = f.read()

import re
for m in re.finditer(r'"sec_active_analysis_title":.*', text):
    print(m.group(0))
