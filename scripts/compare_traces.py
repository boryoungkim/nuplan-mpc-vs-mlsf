"""Compare ego traces of two native_run outputs (no-op regression). Prints max |diff| per field and bit equality."""
import json
import sys

import numpy as np

a, b = (json.load(open(p)) for p in sys.argv[1:3])
ta, tb = a["trace"], b["trace"]
n = min(len(ta), len(tb))
res = {"len": [len(ta), len(tb)], "status": [a["status"], b["status"]]}
for k in ["x", "y", "h", "v", "a"]:
    xa = np.array([r[k] for r in ta[:n]])
    xb = np.array([r[k] for r in tb[:n]])
    res[k] = {"max_abs_diff": float(np.max(np.abs(xa - xb))) if n else None, "bit_equal": bool(np.array_equal(xa, xb))}
print(json.dumps(res))
