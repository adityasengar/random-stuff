"""Exp 17b: does a held-out validation set remove the emulators' slow bias?

  python exp17b_ala2.py SEED

Same data, models and read-out as Exp 17 (multi-lag emulators on 10- and 50-frame bursts), with every
tenth walker held out for validation:
  kinetic head    constant learning rate, checkpoint every 500 steps, keep the one with the lowest
                  validation log-loss (also the 20,000-step cosine head of Exp 17, for comparison)
  monolithic flow read at 5k, 10k, 20k, 40k and 60k steps with its validation loss at each
  factorised flow 60k steps as before; also read with rejection (redraw until the generated frame is
                  in the state the head chose), which makes the head the only source of state changes
Output in ps: exp17_runs/b_s{SEED}.json
"""
import copy
import json
import os
import sys
import time
import numpy as np
import torch
from ala_common import assign, counts, its_rows
from feats import featurize, feat_phipsi
from ala_models import Flow, KHead, coarse_state, N_STATES, NS_SIDE

torch.set_num_threads(1)
SEED = int(sys.argv[1]); BS = 1024; ODE = 25; N_EVAL = int(os.environ.get("N_EVAL", 30000))
SMOKE = int(os.environ.get("SMOKE", 0))                    # 1: tiny run to test the code path
HEAD_N, FLOW_N = (1000, 600) if SMOKE else (20000, 60000)
CKPT = (300, 600) if SMOKE else (5000, 10000, 20000, 40000, 60000)
OUT = os.environ.get("OUT", f"exp17_runs/b_s{SEED}.json")
t0 = time.time()
cell = lambda f: assign(feat_phipsi(f.numpy()))
left_state = torch.arange(N_STATES) // NS_SIDE >= NS_SIDE // 2

X = np.load(f"data/train_s{SEED}.npy"); W, T1 = X.shape[:2]
F = torch.as_tensor(featurize(X)); del X
val_w = torch.arange(W)[torch.arange(W) % 10 == 9]; tr_w = torch.arange(W)[torch.arange(W) % 10 != 9]
ev = torch.as_tensor(np.load("data/eval_feats.npy"))[:N_EVAL]; a_ev = cell(ev); ev_left = left_state[coarse_state(ev)]
row = {"seed": SEED, "train_walkers": len(tr_w), "validation_walkers": len(val_w)}
save = lambda: json.dump(row, open(OUT, "w"), indent=1)
g = torch.Generator().manual_seed(SEED)


def sampler(n, walkers, gen, bs=BS):
    nb = (T1 - 1) // n
    def draw():
        w = walkers[torch.randint(0, len(walkers), (bs,), generator=gen)]
        l = torch.randint(1, n + 1, (bs,), generator=gen)
        s = torch.randint(0, nb, (bs,), generator=gen) * n + (torch.rand(bs, generator=gen) * (n - l + 1)).long()
        return F[w, s], l, F[w, s + l]
    return draw


@torch.no_grad()
def sample(x, lag, flow, head=None, reject=0):
    lg = torch.full((len(x),), lag); st = head.sample(x, lg) if head is not None else None
    y = flow.sample(x, lg, st, ODE)
    for _ in range(reject):
        bad = coarse_state(y) != st
        if not bad.any():
            break
        y[bad] = flow.sample(x[bad], lg[bad], st[bad], ODE)
    return y, st


def read(flow, head, lag, nsteps, reject=0):
    x = ev; first = None
    for _ in range(nsteps):
        x, st = sample(x, lag, flow, head, reject)
        if first is None:
            first = (x, st)
    ts = its_rows(counts(a_ev, cell(x)), lag * nsteps)
    y, st = first; ye = ~left_state[coarse_state(y)]
    r = {"slow": ts[0], "second": ts[1], "bond_std": float(x[:, :9].std(0).mean()),
         "exit_fraction_first_step": float(ye[ev_left].float().mean())}
    if st is not None:
        r["frames_in_head_state_first_step"] = float((coarse_state(y) == st).float().mean())
        r["head_stay_generated_exit"] = float((ye & left_state[st])[ev_left].float().mean())
    return r


torch.manual_seed(SEED)
for n in (10, 50):
    draw = sampler(n, tr_w, g)
    vg = torch.Generator().manual_seed(1000)
    vx, vl, vy = sampler(n, val_w, vg, bs=50000)()                 # fixed validation pairs
    vz0 = torch.randn(vy.shape, generator=vg); vt = torch.rand(len(vy), generator=vg)

    # kinetic head with early stopping on the validation log-loss
    head = KHead(256, 3); opt = torch.optim.Adam(head.parameters(), 1e-3); best = (1e9, 0, None); curve = []
    for it in range(1, HEAD_N + 1):
        x, l, y = draw(); loss = head.loss(x, l, y); opt.zero_grad(); loss.backward(); opt.step()
        if it % 500 == 0:
            with torch.no_grad():
                v = float(head.loss(vx, vl, vy))
            curve.append(round(v, 4))
            if v < best[0]:
                best = (v, it, copy.deepcopy(head.state_dict()))
    head_sel = KHead(256, 3); head_sel.load_state_dict(best[2]); head_sel.eval()
    row[f"n{n}_head_selected_step"] = best[1]; row[f"n{n}_head_validation_curve"] = curve

    # the Exp 17 head: 20,000 steps, cosine schedule, no validation
    head20 = KHead(256, 3); opt = torch.optim.Adam(head20.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, HEAD_N)
    for it in range(HEAD_N):
        x, l, y = draw(); loss = head20.loss(x, l, y); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    head20.eval()
    with torch.no_grad():
        row[f"n{n}_head20k_validation"] = float(head20.loss(vx, vl, vy))
        for nm, h in (("selected", head_sel), ("20k", head20)):
            p = torch.softmax(h.logits(ev, torch.full((len(ev),), n)), -1)[:, ~left_state].sum(1)
            row[f"n{n}_head_{nm}_predicted_exit_lag{n}"] = float(p[ev_left].mean())
    save()

    # factorised flow (60k, as in Exp 17)
    fact = Flow(256, 3, states=True); opt = torch.optim.Adam(fact.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, FLOW_N)
    for it in range(FLOW_N):
        x, l, y = draw(); loss = fact.loss(x, l, y, coarse_state(y)); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    fact.eval()
    k = 50 // n
    row[f"n{n}_layer_selected_lag50"] = read(fact, head_sel, n, k)
    row[f"n{n}_layer_selected_reject_lag50"] = read(fact, head_sel, n, k, reject=5)
    row[f"n{n}_layer_selected_reject_lag500"] = read(fact, head_sel, n, 10 * k, reject=5)
    row[f"n{n}_layer_20k_lag50"] = read(fact, head20, n, k)
    row[f"n{n}_layer_20k_reject_lag50"] = read(fact, head20, n, k, reject=5)
    save()

    # monolithic flow, read along training
    mono = Flow(256, 3); opt = torch.optim.Adam(mono.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, FLOW_N)
    for it in range(1, FLOW_N + 1):
        x, l, y = draw(); loss = mono.loss(x, l, y); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it in CKPT:
            mono.eval()
            with torch.no_grad():
                zt = (1 - vt[:, None]) * vz0 + vt[:, None] * vy
                v = float(((mono.v(zt, vt, vx, vl) - (vy - vz0)) ** 2).mean())
            r = read(mono, None, n, k); r["validation_loss"] = v
            row[f"n{n}_mono_{it}_lag50"] = r; save(); mono.train()
    row[f"seconds_n{n}"] = round(time.time() - t0); save()
