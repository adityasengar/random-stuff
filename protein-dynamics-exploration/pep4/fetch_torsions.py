"""Download tetrapeptide MD from the MDGen data set and keep only the torsion angles.

For each peptide: fetch NAME.xtc (about 0.23 GB, 100 ns, frames every 0.1 ps) and NAME.pdb from
Hugging Face (bjing-mit/tetrapeptide-sims), compute backbone and side-chain torsions at every
--stride-th frame, save data/NAME.npz (angles in radians as float16, one label per column) and
delete the trajectory. Peptides already done are skipped, so the script can be restarted.

  python fetch_torsions.py --split 4AA_test.csv                 # the 100 test peptides
  python fetch_torsions.py --split 4AA_train.csv --n 400 --seed 0   # a random 400 of the 3109 training peptides
"""
import argparse, csv, os, subprocess, sys, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

URL = "https://huggingface.co/datasets/bjing-mit/tetrapeptide-sims/resolve/main/4AA_sims/{n}/{n}.{ext}"


def torsions(traj):
    import mdtraj as md
    cols, labels = [], []
    for name, f in (("phi", md.compute_phi), ("psi", md.compute_psi), ("chi1", md.compute_chi1), ("chi2", md.compute_chi2),
                    ("chi3", md.compute_chi3), ("chi4", md.compute_chi4)):
        idx, ang = f(traj)
        for k in range(ang.shape[1]):
            res = traj.topology.atom(int(idx[k][1])).residue
            cols.append(ang[:, k]); labels.append(f"{res.index + 1}:{res.name}:{name}")      # position 1 to 4, residue name, torsion
    return np.stack(cols, 1).astype(np.float16), labels


def one(name, out, tmp, stride):
    import mdtraj as md
    dst = f"{out}/{name}.npz"
    if os.path.exists(dst):
        return name, "have", 0.0
    t0 = time.time()
    for ext in ("pdb", "xtc"):
        r = subprocess.run(["curl", "-L", "--fail", "-s", "--retry", "5", "--retry-delay", "10", "-o", f"{tmp}/{name}.{ext}", URL.format(n=name, ext=ext)])
        if r.returncode != 0:
            return name, f"download failed ({ext}, curl {r.returncode})", time.time() - t0
    try:
        tr = md.load(f"{tmp}/{name}.xtc", top=f"{tmp}/{name}.pdb", stride=stride)
        ang, labels = torsions(tr)
        np.savez(dst + ".tmp.npz", ang=ang, labels=np.array(labels), dt_ps=float(tr.time[1] - tr.time[0]), n_frames=tr.n_frames)
        os.replace(dst + ".tmp.npz", dst)
        msg = f"ok {ang.shape} dt {tr.time[1] - tr.time[0]:.2f} ps"
    except Exception as e:
        msg = f"error {e}"
    for ext in ("pdb", "xtc"):
        if os.path.exists(f"{tmp}/{name}.{ext}"):
            os.remove(f"{tmp}/{name}.{ext}")
    return name, msg, time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True); ap.add_argument("--n", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data"); ap.add_argument("--tmp", default="data/tmp"); ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    names = [r["name"] for r in csv.DictReader(open(a.split))]
    if a.n:
        names = sorted(np.random.default_rng(a.seed).choice(names, a.n, replace=False).tolist())
    os.makedirs(a.tmp, exist_ok=True)
    t0 = time.time(); done = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(one, n, a.out, a.tmp, a.stride) for n in names]):
            name, msg, dt = fut.result(); done += 1
            print(f"{done}/{len(names)} {name} {msg} {dt:.0f}s  elapsed {time.time() - t0:.0f}s", flush=True)
