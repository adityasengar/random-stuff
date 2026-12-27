"""Exp 17 summary: every estimate divided by what MD gives through the same read-out at the same lag."""
import glob
import json

import numpy as np

cal = json.load(open("exp17_calib.json"))["md_read"]
runs = [json.load(open(f)) for f in sorted(glob.glob("exp17_runs/s*.json"))]
REF = {"classical_n10_lag10": "lag10", "classical_n50_lag10": "lag10", "classical_lag1": "lag1"}


def ref_of(key):
    if key in REF:
        return REF[key]
    for l in ("lag500", "lag50"):
        if l in key:
            return l


def val(r, key, what):
    v = r.get(key)
    if v is None:
        return None
    if isinstance(v, dict):
        return v[what]
    if isinstance(v, list):
        return v[0] if what == "slow" else v[1]
    return v if what == "slow" else None


keys = [k for k in runs[0] if ref_of(k) and not k.startswith("seconds")]
for r in runs[1:]:
    keys += [k for k in r if ref_of(k) and k not in keys and not k.startswith("seconds")]

for what in ("slow", "second"):
    print(f"\n{what} timescale, estimate / MD at the same lag   (MD: " +
          ", ".join(f"{l} {cal[l][what]:.0f}" for l in ("lag1", "lag10", "lag50", "lag500")) + " ps)")
    print(f"{'row':34s} " + " ".join(f"s{r['seed']:<5d}" for r in runs) + "  mean  |log| ")
    for k in keys:
        rs = [None if val(r, k, what) is None else val(r, k, what) / cal[ref_of(k)][what] for r in runs]
        ok = np.array([x for x in rs if x is not None and np.isfinite(x)])
        if len(ok) == 0:
            continue
        cells = " ".join("  -   " if x is None else f"{x:6.2f}" for x in rs)
        print(f"{k:34s} {cells} {ok.mean():5.2f} {np.abs(np.log(ok)).mean():5.2f}")

print("\nbond-length spread of generated frames / MD (1.00 is right)")
for k in keys:
    b = [r[k]["bond_std"] for r in runs if isinstance(r.get(k), dict)]
    if b:
        print(f"{k:34s} " + " ".join(f"{x:6.2f}" for x in b))
print("\nexits in training data:", [r["exits_in_training_data"] for r in runs])
