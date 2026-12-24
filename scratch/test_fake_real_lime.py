import sys
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from predictor import get_cached_predictor

SAMPLE_REAL = (
    "U.S. consumer sentiment rose in early December to its highest level since January 2015, "
    "driven by a surge in optimism following the presidential election, according to a survey "
    "released on Friday. The University of Michigan said its preliminary consumer sentiment index "
    "for December was 98.0, compared with 93.8 in November and higher than the median forecast of 94.5 "
    "among economists polled by Reuters. The survey's current conditions index rose to 112.1 from 107.3, "
    "while the expectations index rose to 88.9 from 85.2."
)

SAMPLE_FAKE = (
    "BREAKING: Secret documents leaked from an anonymous insider prove that the entire election "
    "database was compromised by covert foreign operatives working from an underground bunker. "
    "Mainstream media is refusing to cover this catastrophic bombshell revelation! Multiple high-ranking "
    "officials have allegedly fled the country after whistleblower testimony exposed the coordinated scheme. "
    "Share this report everywhere before it gets banned from the internet!"
)

predictor = get_cached_predictor("best_model")

print("Testing Real sample...", flush=True)
res_real = predictor.predict(SAMPLE_REAL, explain=True, num_features=10)
print(f"REAL SAMPLE -> Label: {res_real['label']}, Conf: {res_real['confidence']}%, Prob(Real): {res_real['prob_real']}%, Prob(Fake): {res_real['prob_fake']}%", flush=True)
assert res_real["label"] == "Real", f"Expected Real, got {res_real['label']}"
assert res_real["explanation"] is not None, "LIME explanation should be present"
assert len(res_real["explanation"]["features"]) > 0, "LIME features should be present"

print("\nTesting Fake sample...", flush=True)
res_fake = predictor.predict(SAMPLE_FAKE, explain=True, num_features=10)
print(f"FAKE SAMPLE -> Label: {res_fake['label']}, Conf: {res_fake['confidence']}%, Prob(Real): {res_fake['prob_real']}%, Prob(Fake): {res_fake['prob_fake']}%", flush=True)
assert res_fake["label"] == "Fake", f"Expected Fake, got {res_fake['label']}"
assert res_fake["explanation"] is not None, "LIME explanation should be present"
assert len(res_fake["explanation"]["features"]) > 0, "LIME features should be present"

print("\nLIME Top 5 features for Fake sample:")
for f in res_fake["explanation"]["features"][:5]:
    print(f"  {f['word']}: {f['weight']:+.4f} (supports {f['influence']})")

print("\nALL PREDICTOR & LIME CHECKS PASSED SUCCESSFULLY!")
