"""Exp 16 summary: every estimate divided by what MD itself reads through the same read-out."""
import glob
import json
import numpy as np

cal = json.load(open("exp16_calib.json"))["md_read"]; md = lambda k: cal[k]["eval_cells"]
runs = [json.load(open(f)) for f in sorted(glob.glob("exp16_runs/*.json"))]
fmt = lambda v: "  -  " if v is None or not np.isfinite(v) else f"{v:5.2f}"
for n in (10, 50):
    rs = [r for r in runs if r["n"] == n]
    if not rs:
        continue
    print(f"\n{n}-step bursts, seeds {[r['seed'] for r in rs]}, bursts touching both side wells {[r['bursts_touching_both_side_wells'] for r in rs]}")
    rows = [("classical, all pairs lag 10", lambda r: r.get("classical_all_pairs_lag10"), "lag10"),
            ("one-step rollout, lag 100", lambda r: r.get("one_step_rollout_lag100"), "lag100"),
            ("multi-lag rollout, lag 100", lambda r: r.get("multi_lag_rollout_lag100"), "lag100"),
            ("multi-lag rollout, lag 1000", lambda r: r.get("multi_lag_rollout_lag1000"), "lag1000")]
    for g in ("0.99", "0.999"):
        for st in ("100000", "200000"):
            rows.append((f"geometric g={g}, {int(st)//1000}k steps", lambda r, g=g, st=st: r.get(f"geometric_horizon_g{g}", {}).get(st), f"geo{g}"))
    for name, fn, key in rows:
        v = [None if fn(r) is None else fn(r) / md(key) for r in rs]
        ok = [x for x in v if x is not None and np.isfinite(x)]
        male = np.mean(np.abs(np.log(ok))) if ok else float("nan")
        print(f"  {name:32s} " + " ".join(fmt(x) for x in v) + f"   | mean {np.mean(ok) if ok else float('nan'):.2f}  mean abs log err {male:.2f}")
    for g in ("0.99", "0.999"):
        for r in rs:
            ck = r.get(f"geometric_horizon_g{g}")
            if ck:
                print(f"    g={g} seed {r['seed']} checkpoints: " + " ".join(fmt(v / md(f'geo{g}')) for v in ck.values()))
