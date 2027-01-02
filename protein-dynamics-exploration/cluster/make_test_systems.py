"""Self-test data for kinetics_ratio.py from alanine dipeptide runs (heavy atoms, frames every 1 ps).

Writes three "systems" whose generated trajectory is (a) independent MD, so the ratio should be 1,
(b) MD played at double speed, ratio 0.5, (c) MD played at half speed, ratio 2.
  python make_test_systems.py ../ala2/data/pilot_obc_300.npy testdata
"""
import os, sys
import numpy as np
import mdtraj as md

x = np.load(sys.argv[1]); out = sys.argv[2]; os.makedirs(f"{out}/md", exist_ok=True); os.makedirs(f"{out}/gen", exist_ok=True)
top = md.Topology(); ch = top.add_chain()
spec = [("ACE", ["CH3", "C", "O"]), ("ALA", ["N", "CA", "CB", "C", "O"]), ("NME", ["N", "C"])]
el = {"C": md.element.carbon, "N": md.element.nitrogen, "O": md.element.oxygen}
atoms = [top.add_atom(n, el[n[0]], r) for res, names in spec for r in [top.add_residue(res, ch)] for n in names]
for i, j in [(1, 0), (3, 1), (4, 3), (6, 4), (8, 6), (9, 8), (2, 1), (5, 4), (7, 6)]:
    top.add_bond(atoms[i], atoms[j])
W, T = x.shape[:2]; h = W // 2
def write(path, arr, dt):
    t = md.Trajectory(arr.reshape(-1, 10, 3), top, time=np.arange(arr.shape[0] * arr.shape[1]) * dt)
    t.save(path + ".xtc"); t[0].save(path + ".pdb")
for name, gen in (("same", x[h:]), ("fast2x", x[h:, ::2]), ("slow2x", np.repeat(x[h:], 2, axis=1))):
    os.makedirs(f"{out}/md/{name}", exist_ok=True)
    write(f"{out}/md/{name}/{name}", x[:h], 1.0); write(f"{out}/gen/{name}", gen, 1.0)
print("blocks of", T, "frames (MD and 'same'),", T // 2, "(fast2x),", T * 2, "(slow2x)")
