"""Exp 17: emulator kinetics on a real molecule (alanine dipeptide, implicit solvent, 300 K).

  python exp17_ala2.py SEED

Training data: data/train_s{SEED}.npy (stratified starts, frames every 1 ps), cut into bursts of 10 or
50 frames. Target: the slowest relaxation (exit from the left-handed region, phi > 0).

Estimates of the slow timescale, all read on the same 18 x 18 torsion grid with row-normalised
transition matrices:
  classical      grid model from all pairs 10 frames apart inside the bursts
  one-step       flow emulator for a 1 ps step, rolled out 50 steps
  multi-lag      flow emulator with the lag as input (lags 1..n uniformly), rolled out to 50 and 500 ps
  + kinetic layer: the same two emulators factorised into a classifier for the destination
                 torsion state and a flow conditioned on it
Emulator read-outs start from fixed evaluation frames (data/eval_feats.npy). Output in time units (ps):
exp17_runs/s{SEED}.json. Divide by the MD values in exp17_calib.json (same lag) to get ratios.
"""
import json
import os
import sys
import time
import numpy as np
import torch
from ala_common import assign, counts
from feats import featurize, feat_phipsi
from ala_models import Flow, KHead, emulate, coarse_state, N_STATES, NS_SIDE

torch.set_num_threads(1)
SEED = int(sys.argv[1])
STEPS = int(os.environ.get("STEPS", 60000)); HEAD_STEPS = int(os.environ.get("HEAD_STEPS", 20000))
HID, LAY, BS = int(os.environ.get("HID", 256)), int(os.environ.get("LAY", 3)), 1024
ODE = int(os.environ.get("ODE", 25))                       # midpoint steps (2 network calls each)
N_EVAL = int(os.environ.get("N_EVAL", 60000))
OUT = os.environ.get("OUT", f"exp17_runs/s{SEED}.json")
t0 = time.time()


def its_rows(C, lag, k=2):
    """Timescales (ps) from the row-normalised grid matrix; cells without a row are dropped."""
    kk = C.sum(1) > 0
    while True:
        S = C[np.ix_(kk, kk)]; ok = S.sum(1) > 0
        if ok.all():
            break
        kk[np.flatnonzero(kk)[~ok]] = False
    w = np.sort(np.real(np.linalg.eigvals(S / S.sum(1, keepdims=True))))[::-1][1:k + 1]
    return [float(-lag / np.log(x)) if 0 < x < 1 else float("nan") for x in w]


cell = lambda f: assign(feat_phipsi(f.numpy() if torch.is_tensor(f) else f))

if __name__ == "__main__":
    os.makedirs("exp17_runs", exist_ok=True)
    X = np.load(f"data/train_s{SEED}.npy"); W, T1 = X.shape[:2]
    F = torch.as_tensor(featurize(X)); del X                         # (W, T+1, 31)
    A = cell(F)
    ev = torch.as_tensor(np.load("data/eval_feats.npy"))[:N_EVAL]; a_ev = cell(ev)
    row = {"seed": SEED, "walkers": W, "frames": T1 - 1, "steps": STEPS, "hidden": HID, "layers": LAY, "ode_midpoint_steps": ODE,
           "n_eval": len(ev), "exits_in_training_data": int(((A[:, :-1] // 18 >= 9) & (A[:, 1:] // 18 < 9)).sum())}
    save = lambda: json.dump(row, open(OUT, "w"), indent=1)
    g = torch.Generator().manual_seed(SEED)

    def sampler(n, one_step):
        nb = (T1 - 1) // n                                           # bursts per walker
        def draw():
            w = torch.randint(0, W, (BS,), generator=g)
            if one_step:
                s = torch.randint(0, T1 - 1, (BS,), generator=g); l = torch.ones(BS, dtype=torch.long)
            else:
                l = torch.randint(1, n + 1, (BS,), generator=g)
                s = torch.randint(0, nb, (BS,), generator=g) * n + (torch.rand(BS, generator=g) * (n - l + 1)).long()
            return F[w, s], l, F[w, s + l]
        return draw

    def train(model, draw, steps, with_state=False):
        opt = torch.optim.Adam(model.parameters(), 1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for it in range(steps):
            x, l, y = draw()
            loss = model.loss(x, l, y, coarse_state(y)) if with_state else model.loss(x, l, y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        return model.eval()

    def read(flow, head, lag, nsteps, tilt=None):
        x = ev
        for _ in range(nsteps):
            x = emulate(x, lag, flow, head, steps=ODE, tilt=tilt)
        ts = its_rows(counts(a_ev, cell(x)), lag * nsteps)
        bond_std = float(x[:, :9].std(0).mean())                     # 1.0 for MD
        return {"slow": ts[0], "second": ts[1], "bond_std": bond_std}

    # classical, all pairs inside bursts
    for n in (10, 50):
        nb = (T1 - 1) // n; Ab = A[:, :nb * n + 1]
        C = sum(counts(Ab[:, b * n:b * n + n + 1][:, :-10], Ab[:, b * n:b * n + n + 1][:, 10:]) for b in range(nb))
        row[f"classical_n{n}_lag10"] = its_rows(C, 10)
    C = counts(A[:, :-1], A[:, 1:]); row["classical_lag1"] = its_rows(C, 1); save()

    torch.manual_seed(SEED)
    for name, n, one in (("one_step", 1, True), ("multi_lag_n10", 10, False), ("multi_lag_n50", 50, False)):
        draw = sampler(n, one)
        mono = train(Flow(HID, LAY), draw, STEPS)
        fact = train(Flow(HID, LAY, states=True), draw, STEPS, with_state=True)
        head = train(KHead(HID, 3), draw, HEAD_STEPS)
        for tag, fl, hd in (("", mono, None), ("_layer", fact, head)):
            if one:
                row[f"one_step{tag}_lag50"] = read(fl, hd, 1, 50)
            else:
                row[f"{name}{tag}_lag50"] = read(fl, hd, n, 50 // n)
                row[f"{name}{tag}_lag500"] = read(fl, hd, n, 500 // n)
            save()
        if name == "multi_lag_n50":
            # control: halve the probability of leaving the left-handed region in the kinetic layer
            dest_left = (torch.arange(N_STATES) // NS_SIDE >= NS_SIDE // 2)
            def tilt(x):
                src_left = coarse_state(x) // NS_SIDE >= NS_SIDE // 2
                return torch.where(src_left[:, None] & ~dest_left[None, :], torch.tensor(float(np.log(0.5))), torch.tensor(0.0))
            row["control_halved_exit_lag50"] = read(fact, head, n, 1, tilt=tilt)
            if SEED == 0:
                for o in (10, 50, 100):
                    x = emulate(ev, 50, mono, None, steps=o)
                    row[f"multi_lag_n50_lag50_ode{o}"] = its_rows(counts(a_ev, cell(x)), 50)[0]
        row[f"seconds_{name}"] = round(time.time() - t0); save()
