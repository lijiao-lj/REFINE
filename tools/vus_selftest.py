"""Minimal VUS environment self-test used before full benchmark evaluation."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Support either `project/vus` or a sibling `../vus`, matching the user's server layout.
for p in (ROOT, ROOT.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    import vus
    from vus.metrics import get_metrics
except Exception as exc:
    raise SystemExit(f"VUS IMPORT FAILED: {type(exc).__name__}: {exc}")

print("vus path:", vus.__file__)
y = np.zeros(1000, dtype=np.int64)
y[300:350] = 1
y[700:760] = 1
rng = np.random.RandomState(0)
s = rng.rand(1000)
s[y == 1] += 1.0
s = (s - s.min()) / (s.max() - s.min())
r = get_metrics(s, y, metric="vus", slidingWindow=100)
print(r)
vr = float(r.get("VUS_ROC", np.nan))
vp = float(r.get("VUS_PR", np.nan))
if not (np.isfinite(vr) and np.isfinite(vp)):
    raise SystemExit("VUS SELFTEST FAILED: non-finite output")
print("VUS SELFTEST PASS")
