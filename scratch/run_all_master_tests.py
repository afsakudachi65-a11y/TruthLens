import os
import sys
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import scratch.test_filter_problem1 as t1
import scratch.test_global_i18n as t2
import scratch.test_date_filtering_ist as t3
import scratch.test_news_feed_task10 as t4
import scratch.test_news_handoff_workflow as t5

if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for mod in [t1, t2, t3, t4, t5]:
        suite.addTests(loader.loadTestsFromModule(mod))

    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    if not res.wasSuccessful():
        sys.exit(1)
    print("\n==============================================")
    print("ALL MASTER DEVELOPMENT PROMPT TESTS PASSED! 67/67")
    print("==============================================")
