import sys
import os
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from streamlit.testing.v1 import AppTest

print("Starting AppTest from app.py...", flush=True)
t0 = time.perf_counter()
at = AppTest.from_file(os.path.join(ROOT_DIR, "app.py"), default_timeout=5)
at.run()
print(f"app.py AppTest completed in {time.perf_counter()-t0:.2f}s", flush=True)
print("Exceptions:", at.exception)
