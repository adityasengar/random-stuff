"""Print a summary table of the exp12 runs (slow timescale ratio; second in brackets if present)."""
import glob, json, sys
from collections import defaultdict
pot = sys.argv[1] if len(sys.argv) > 1 else "three"
runs = defaultdict(list)
for f in sorted(glob.glob(f"exp12_runs/{pot}_g*.json")):
    r = json.load(open(f)); runs[(r["gamma"], r["n"])].append(r)
def fmt(v): return "  -  " if v is None else "/".join(f"{x:.2f}" for x in v)
for (g, n), rs in sorted(runs.items()):
    print(f"gamma={g} n={n} bursts={rs[0]['bursts']} bootstrapped share={rs[0]['share_bootstrapped_targets']:.2f}")
    for key in ("classical_lag1", "classical_lagn", "one_step_emulator", "lag_conditioned_at_n"):
        if key in rs[0]: print(f"   {key:24s} " + "  ".join(fmt(r.get(key)) for r in rs))
    for ck in rs[0]["bootstrapped"]:
        print(f"   bootstrapped @{int(ck):>6d}     " + "  ".join(fmt(r["bootstrapped"][ck]) for r in rs))
