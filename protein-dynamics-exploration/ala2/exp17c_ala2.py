"""Exp 17c: kinetic layer with a counted head instead of a learned one.

  python exp17c_ala2.py SEED

The factorised flow of Exp 17 (destination state as an input) is kept. The destination state is drawn
from a transition matrix counted on the 18 x 18 torsion grid (all pairs 10 frames apart inside the
bursts, raised to the power lag / 10), summed over the fine cells of each coarse state. Generated
frames are redrawn until they are in the chosen state. If the generator leaves the distribution
inside each state alone, the emulator's slow timescale is the classical one, with full structures.
Output in ps: exp17_runs/c_s{SEED}.json; the flow weights go to data/.
"""
import json
import os
import sys
import time
import numpy as np
import torch
from ala_common import assign, counts, its_rows, NBIN
from feats import featurize, feat_phipsi
from ala_models import Flow, coarse_state, N_STATES, NS_SIDE

torch.set_num_threads(1)
SEED = int(sys.argv[1]); BS = 1024; ODE = 25; N_EVAL = int(os.environ.get("N_EVAL", 30000))
FLOW_N = int(os.environ.get("FLOW_N", 60000)); OUT = os.environ.get("OUT", f"exp17_runs/c_s{SEED}.json")
t0 = time.time()
cell = lambda f: assign(feat_phipsi(f.numpy()))
left_state = torch.arange(N_STATES) // NS_SIDE >= NS_SIDE // 2
fine = np.arange(NBIN * NBIN); R = NBIN // NS_SIDE
AGG = np.zeros((NBIN * NBIN, N_STATES)); AGG[fine, (fine // NBIN // R) * NS_SIDE + (fine % NBIN) // R] = 1

X = np.load(f"data/train_s{SEED}.npy"); W, T1 = X.shape[:2]
F = torch.as_tensor(featurize(X)); del X
A = cell(F)
assert (torch.as_tensor(AGG[A[:50].ravel()].argmax(1)) == coarse_state(F[:50]).reshape(-1)).all()
ev = torch.as_tensor(np.load("data/eval_feats.npy"))[:N_EVAL]; a_ev = cell(ev); ev_left = left_state[coarse_state(ev)]
row = {"seed": SEED}
save = lambda: json.dump(row, open(OUT, "w"), indent=1)
g = torch.Generator().manual_seed(SEED); torch.manual_seed(SEED)


def counted_head(n):
    """P(coarse destination | fine source cell) at lag n, from lag-10 counts inside n-frame bursts."""
    nb = (T1 - 1) // n
    C = sum(counts(A[:, b * n:b * n + n + 1][:, :-10], A[:, b * n:b * n + n + 1][:, 10:]) for b in range(nb))
    cl = its_rows(C, 10); norow = C.sum(1) == 0; C[norow, norow] = 1    # unseen cells: stay
    T = np.linalg.matrix_power(C / C.sum(1, keepdims=True), n // 10)
    return torch.as_tensor(T @ AGG), int((norow[a_ev]).sum()), cl


@torch.no_grad()
def step(x, lag, flow, P, reject=5):
    st = torch.multinomial(P[torch.as_tensor(cell(x))].float(), 1).squeeze(-1)
    lg = torch.full((len(x),), lag); y = flow.sample(x, lg, st, ODE)
    for _ in range(reject):
        bad = coarse_state(y) != st
        if not bad.any():
            break
        y[bad] = flow.sample(x[bad], lg[bad], st[bad], ODE)
    return y, st


def read(flow, P, lag, nsteps):
    x = ev; first = None
    for _ in range(nsteps):
        x, st = step(x, lag, flow, P)
        if first is None:
            first = (x, st)
    ts = its_rows(counts(a_ev, cell(x)), lag * nsteps); y, st = first
    return {"slow": ts[0], "second": ts[1], "bond_std": float(x[:, :9].std(0).mean()),
            "exit_fraction_first_step": float((~left_state[coarse_state(y)])[ev_left].float().mean()),
            "frames_in_head_state_first_step": float((coarse_state(y) == st).float().mean())}


for n in (10, 50):
    P, unseen, cl = counted_head(n)
    row[f"n{n}_classical_lag10"] = cl; row[f"n{n}_eval_starts_in_unseen_cells"] = unseen
    nb = (T1 - 1) // n
    flow = Flow(256, 3, states=True); opt = torch.optim.Adam(flow.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, FLOW_N)
    for it in range(FLOW_N):
        w = torch.randint(0, W, (BS,), generator=g); l = torch.randint(1, n + 1, (BS,), generator=g)
        s = torch.randint(0, nb, (BS,), generator=g) * n + (torch.rand(BS, generator=g) * (n - l + 1)).long()
        x, y = F[w, s], F[w, s + l]
        loss = flow.loss(x, l, y, coarse_state(y)); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    flow.eval(); torch.save(flow.state_dict(), f"data/fact_n{n}_s{SEED}.pt")
    k = 50 // n
    row[f"n{n}_counted_layer_lag50"] = read(flow, P, n, k); save()
    row[f"n{n}_counted_layer_lag500"] = read(flow, P, n, 10 * k)
    row[f"seconds_n{n}"] = round(time.time() - t0); save()
