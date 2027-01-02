"""Per-torsion kinetics of trajectories from any source, through the read-outs of Exp 20.

Use: score an emulator's generated trajectories (for example MDGen's) or a different MD run against
the reference MD of the same peptides, unit by unit, with the states of the training peptides.

  1. convert both sets of trajectories to torsion files (see fetch_torsions.py, --local);
  2. python exp20_external.py --ref data --gen data_gen --gen_dt_ps 10 --states states_train400.json

Reported per torsion, generated against reference: transitions per 100 ns at lags of 50 and 500 ps
(reference / generated: above 1 means the generated trajectory has too few), and the slowest
relaxation time of each unit at both lags (generated / reference: below 1 means too fast), for
units with at least 20 transitions in the reference (at 500 ps only units whose reference time at
50 ps is at least 250 ps). Times are read in 50 ns pieces and the logs averaged, so trajectories of
different length can be compared. The row "reference, 2nd 50 ns / 1st" compares the two halves of the
first 100 ns of the reference: the noise level of one 50 ns piece against another.

--states: states fitted on the 400 training peptides of Exp 18 to 20 (states_train400.json, written
by --save_states on a machine that has the training torsion files). Both trajectories are read every
50 ps; a generated trajectory must have a frame spacing that divides 50 ps.
"""
import argparse
import json
import numpy as np
from pep_common import HERE, DATA, split, have, fit_states, save_states, load_states
from exp20_rollout import frames, count, piece_times, torsion_feats, analyse, PIECE, RESOLVED, TORS, NS

LAG = 50


def basic(S, k, K):
    """Transitions per 100 ns at both lags, and unit times read in 50 ns pieces (mean of the logs over the pieces)."""
    C1, C10 = count(S, K, 1), count(S, K, 10); n = len(S); off = ~np.eye(K, dtype=bool)
    return {"ev50": C1 * off * (100000 / LAG) / (n - 1), "ev500": C10 * off * (100000 / LAG) / (n - 10), "t50": piece_times(S, K, k, 1), "t500": piece_times(S, K, k, 10), "n": (C1 * off).sum((-1, -2))}


if __name__ == "__main__":
    import os
    ap = argparse.ArgumentParser(); ap.add_argument("--ref", default=DATA); ap.add_argument("--gen"); ap.add_argument("--gen_dt_ps", type=float, default=10.0)
    ap.add_argument("--ref_dt_ps", type=float, default=1.0); ap.add_argument("--states", default=f"{HERE}/states_train400.json")
    ap.add_argument("--split", default="4AA_test.csv"); ap.add_argument("--save_states", action="store_true"); ap.add_argument("--out", default=None)
    ap.add_argument("--pep_states", type=int, default=20); ap.add_argument("--pep_lag_ps", type=float, default=200.0); a = ap.parse_args()
    if a.save_states:
        save_states(fit_states(have(split("4AA_train.csv"))), a.states); print(f"wrote {a.states}"); raise SystemExit
    states = load_states(a.states); K = max(len(s["bounds"]) for s in states.values())
    names = [n for n in split(a.split) if os.path.exists(f"{a.ref}/{n}.npz") and os.path.exists(f"{a.gen}/{n}.npz")]
    sr, sg = LAG / a.ref_dt_ps, LAG / a.gen_dt_ps
    assert sr == int(sr) and sg == int(sg), "frame spacings must divide 50 ps"
    for d, dt, what in ((a.ref, a.ref_dt_ps, "reference"), (a.gen, a.gen_dt_ps, "generated")):     # the spacing is taken from the command line, not from the files
        stored = float(np.load(f"{d}/{names[0]}.npz")["dt_ps"])
        if abs(stored - dt) > 1e-6:
            print(f"note: the {what} files record {stored:g} ps between frames; they are read as {dt:g} ps, as given (MDGen writes 10 ps frames with a 1 ps time stamp)")
    nf = lambda d, s: min(int(np.load(f"{d}/{n}.npz")["n_frames"]) for n in names) // int(s)
    Dr = frames(names, states, int(sr), a.ref, nf(a.ref, sr)); Dg = frames(names, states, int(sg), a.gen, nf(a.gen, sg)); k = Dr["k"]
    assert (Dg["k"] == k).all(), "reference and generated trajectories do not have the same torsions"
    Sr = Dr["st"].transpose(1, 0, 2)[:, :, None, :]; Sg = Dg["st"].transpose(1, 0, 2)[:, :, None, :]
    R, G = basic(Sr, k, K), basic(Sg, k, K); H1, H2 = basic(Sr[:PIECE], k, K), basic(Sr[PIECE:2 * PIECE], k, K)
    print(f"{len(names)} peptides; reference {len(Sr) * LAG / 1000:.0f} ns, generated {len(Sg) * LAG / 1000:.0f} ns, both read every {LAG} ps")
    tor = np.array([TORS[s % 6] for s in range(NS)]); res = {}
    print(f"\n{'torsion':8s}{'units':>6s}{'with ref.':>10s}   {'source':24s}{'transitions 50 ps':>19s}{'transitions 500 ps':>20s}{'time 50 ps':>12s}{'error':>8s}{'time 500 ps':>13s}{'error':>8s}")
    for t in TORS:
        u = (k >= 2) & (tor == t)[None]
        if not u.any():
            continue
        res[t] = {}
        for label, X, Y in (("generated", G, R), ("reference, 2nd 50 ns / 1st", H2, H1)):
            ok = u & (Y["n"] >= 20 * len(Sr[:PIECE] if Y is H1 else Sr) / len(Sr)) & np.isfinite(Y["t50"])
            d = {"units": int(u.sum()), "with_ref": int(ok.sum()), "ev50": float(Y["ev50"][u].sum() / max(X["ev50"][u].sum(), 1e-9)), "ev500": float(Y["ev500"][u].sum() / max(X["ev500"][u].sum(), 1e-9))}
            for key in ("t50", "t500"):
                sel = ok & ((key == "t50") | (Y["t50"] >= RESOLVED)); x = np.log(X[key][sel] / Y[key][sel]); x = x[np.isfinite(x)]; d[key + "_n"] = int(len(x))
                d[key + "_ratio"] = float(np.exp(np.median(x))) if len(x) >= 5 else float("nan"); d[key + "_error"] = float(np.median(np.abs(x))) if len(x) >= 5 else float("nan")
            res[t][label] = d
            print(f"{t:8s}{d['units']:6d}{d['with_ref']:10d}   {label:24s}{d['ev50']:19.2f}{d['ev500']:20.2f}{d['t50_ratio']:12.2f}{d['t50_error']:8.2f}{d['t500_ratio']:13.2f}{d['t500_error']:8.2f}")
    print("in the reference rows the second 50 ns of the reference is scored against the first as if it were generated: transitions are first / second, times second / first")
    # the peptide's slowest timescale, read-out of cluster/kinetics_ratio.py as in Exp 20: states from the first 50 ns of the reference,
    # its second 50 ns scored against the generated trajectory at equal lengths; both on torsion features every 50 ps
    import types, warnings
    warnings.filterwarnings("ignore")
    pa = types.SimpleNamespace(md_dt_ps=float(LAG), md_stride=1, gen_dt_ps=float(LAG), block_ps=12500.0, fit="first", tica_lag_ps=a.pep_lag_ps, lag_ps=a.pep_lag_ps, states=a.pep_states, bootstrap=0)
    rows = []
    for p in range(len(names)):
        try:
            r = analyse(torsion_feats(Dr["ang"][p, :2 * PIECE]), torsion_feats(Dg["ang"][p]), pa, np.random.default_rng(0)); rows.append((r["ratio_t1"], r["resolved"], r["t1_md_ps"], r["null_ratio_t1"]))
        except Exception:
            rows.append((np.nan, False, np.nan, np.nan))
    rows = np.array(rows, float); ok = (rows[:, 1] > 0) & np.isfinite(rows[:, 0]) & (rows[:, 0] > 0); x = np.log(rows[ok, 0])
    res["peptide"] = {"n": int(ok.sum()), "of": len(names), "ratio": float(np.exp(np.median(x))), "error": float(np.median(np.abs(x))), "q25": float(np.exp(np.percentile(x, 25))), "q75": float(np.exp(np.percentile(x, 75))),
                      "names": names, "ratios": rows[:, 0].tolist(), "resolved": ok.tolist(), "t1_md_ps": rows[:, 2].tolist()}
    d = res["peptide"]
    print(f"\npeptide slowest timescale, generated / reference (second 50 ns): {d['n']} of {d['of']} peptides resolved; median ratio {d['ratio']:.2f}, "
          f"median absolute log error {d['error']:.2f}, quartiles {d['q25']:.2f} to {d['q75']:.2f}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1); print(f"\nwrote {a.out}")
