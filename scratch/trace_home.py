import sys
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from streamlit.testing.v1 import AppTest

def trace_calls(frame, event, arg):
    if event == 'call':
        filename = frame.f_code.co_filename
        if 'home.py' in filename:
            print(f"CALL {frame.f_code.co_name} at line {frame.f_lineno}", flush=True)
    return trace_calls

sys.settrace(trace_calls)

print("Starting AppTest...", flush=True)
at = AppTest.from_file(os.path.join(ROOT_DIR, "pages", "home.py"), default_timeout=5)
print("Running at.run()...", flush=True)
at.run()
print("Done at.run()!", flush=True)
