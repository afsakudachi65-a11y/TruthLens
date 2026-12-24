import time
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from streamlit.testing.v1 import AppTest

print("Testing plain home.py with AppTest (no pending article)...", flush=True)
t0 = time.perf_counter()
at = AppTest.from_file(os.path.join(ROOT_DIR, "pages", "home.py"), default_timeout=5)
at.run()
print(f"Plain run finished in {time.perf_counter()-t0:.2f}s", flush=True)
print("Exceptions:", at.exception)
