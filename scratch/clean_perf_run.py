import os
import sys
import warnings
import logging

# Suppress Streamlit bare-mode warnings
os.environ["STREAMLIT_LOG_LEVEL"] = "error"
warnings.filterwarnings("ignore")
logging.getLogger("streamlit").setLevel(logging.ERROR)

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scratch.measure_performance_step3 import measure_all

if __name__ == "__main__":
    results = measure_all()
    print("\nSummary Dictionary:")
    for k, v in results.items():
        print(f"  {k:<40}: {v:>10.4f} ms")
