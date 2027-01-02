"""Exp 17 diagnostic: where do the missing exits go?

  python exp17_diag.py SEED

Single emulator step (no chaining) from left-handed starts (phi > 0), multi-lag model trained on
50-frame bursts. Compares the probability of having left the region after 10 and 50 ps:
  MD (reference chunks), training data, the kinetic head's prediction on training starts and on
  fresh starts, and what the factorised emulator generates, split by what the head decided.
Head variants (training length, size) with held-out log-loss show whether the head overfits.
Output: exp17_runs/diag_s{SEED}.json
"""
import glob
import json
import sys
import time
import numpy as np
import torch
from ala_common import phipsi
from feats import featurize
from ala_models import Flow, KHead, coarse_state, N_STATES, NS_SIDE

torch.set_num_threads(1)
SEED = int(sys.argv[1]); BS = 1024; N = 50; LAGS = (10, 50)
t0 = time.time()
left_state = torch.arange(N_STATES) // NS_SIDE >= NS_SIDE // 2
is_left = lambda f: left_state[coarse_state(f)]
out = {"seed": SEED}
save = lambda: json.dump(out, open(f"exp17_runs/diag_s{SEED}.json", "w"), indent=1)

# MD: probability of being outside the left region after lag, given a left start
num = {l: 0 for l in LAGS}; den = {l: 0 for l in LAGS}
for f in sorted(glob.glob("data/ref_*.npy")):
    L = phipsi(np.load(f))[..., 0] > 0
    for l in LAGS:
        num[l] += int((L[:, :-l] & ~L[:, l:]).sum()); den[l] += int(L[:, :-l].sum())
out["md_exit_prob"] = {l: num[l] / den[l] for l in LAGS}
out["md_exit_counts"] = {l: num[l] for l in LAGS}

# held-out pairs from reference chunk 1 (never used for training or evaluation starts)
R = torch.as_tensor(featurize(np.load("data/ref_1.npy")))
rs = np.random.default_rng(0)
held = {}
for l in LAGS:
    w = rs.integers(0, R.shape[0], 200000); s = rs.integers(0, R.shape[1] - l, 200000)
    held[l] = (R[w, s], R[w, s + l])
del R

X = np.load(f"data/train_s{SEED}.npy"); W, T1 = X.shape[:2]
F = torch.as_tensor(featurize(X)); del X
Lt = is_left(F)
nb = (T1 - 1) // N
out["train_exit_prob_all_pairs"] = {l: float((Lt[:, :-l] & ~Lt[:, l:]).sum() / Lt[:, :-l].sum()) for l in LAGS}
inb = {}                                                    # pairs the model can see: inside bursts
for l in LAGS:
    a = torch.cat([Lt[:, b * N:b * N + N + 1 - l] for b in range(nb)], 1)
    c = torch.cat([Lt[:, b * N + l:b * N + N + 1] for b in range(nb)], 1)
    inb[l] = (int((a & ~c).sum()), int(a.sum()))
out["train_exit_prob_in_bursts"] = {l: inb[l][0] / inb[l][1] for l in LAGS}
out["train_exit_pairs_in_bursts"] = {l: inb[l][0] for l in LAGS}
ev = torch.as_tensor(np.load("data/eval_feats.npy")); ev = ev[is_left(ev)]
trl = F[:, :nb * N][Lt[:, :nb * N]]; trl = trl[torch.randperm(len(trl), generator=torch.Generator().manual_seed(0))[:20000]]
save(); print(json.dumps(out, indent=1), flush=True)

g = torch.Generator().manual_seed(SEED)


def draw():
    w = torch.randint(0, W, (BS,), generator=g); l = torch.randint(1, N + 1, (BS,), generator=g)
    s = torch.randint(0, nb, (BS,), generator=g) * N + (torch.rand(BS, generator=g) * (N - l + 1)).long()
    return F[w, s], l, F[w, s + l]


def train(model, steps, with_state=False):
    opt = torch.optim.Adam(model.parameters(), 1e-3); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x, l, y = draw()
        loss = model.loss(x, l, y, coarse_state(y)) if with_state else model.loss(x, l, y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return model.eval()


@torch.no_grad()
def head_stats(head):
    r = {}
    for l in LAGS:
        lg = lambda x: torch.full((len(x),), l)
        pe = lambda x: float(torch.softmax(head.logits(x, lg(x)), -1)[:, ~left_state].sum(1).mean())
        hx, hy = held[l]
        r[l] = {"pred_exit_fresh_starts": pe(ev), "pred_exit_training_starts": pe(trl),
                "heldout_logloss": float(torch.nn.functional.cross_entropy(head.logits(hx, lg(hx)), coarse_state(hy)))}
    x, l, y = zip(*[draw() for _ in range(100)]); x, l, y = torch.cat(x), torch.cat(l), torch.cat(y)
    r["train_logloss"] = float(torch.nn.functional.cross_entropy(head.logits(x, l), coarse_state(y)))
    return r


torch.manual_seed(SEED)
out["heads"] = {}
heads = {}
for name, hid, lay, steps in (("256x3_1k", 256, 3, 1000), ("256x3_3k", 256, 3, 3000), ("256x3_20k", 256, 3, 20000),
                              ("256x3_60k", 256, 3, 60000), ("64x2_20k", 64, 2, 20000)):
    heads[name] = train(KHead(hid, lay), steps)
    out["heads"][name] = head_stats(heads[name]); save()
    print(name, json.dumps(out["heads"][name]), round(time.time() - t0), flush=True)

# factorised emulator, as in exp17: where do exits come from?
fact = train(Flow(256, 3, states=True), 60000, with_state=True)
mono = train(Flow(256, 3), 60000)
out["emulator"] = {}
with torch.no_grad():
    for l in LAGS:
        lg = torch.full((len(ev),), l)
        ym = mono.sample(ev, lg, None, 25)
        r = {"mono_exit": float((~is_left(ym)).float().mean())}
        for hn in ("256x3_20k", "256x3_3k"):
            st = heads[hn].sample(ev, lg); y = fact.sample(ev, lg, st, 25)
            he = ~left_state[st]; ye = ~is_left(y)
            r[hn] = {"head_exit": float(he.float().mean()), "generated_exit": float(ye.float().mean()),
                     "head_exit_generated_stay": float((he & ~ye).float().mean()),
                     "head_stay_generated_exit": float((~he & ye).float().mean()),
                     "generated_in_head_state": float((coarse_state(y) == st).float().mean())}
        out["emulator"][l] = r
out["seconds"] = round(time.time() - t0); save()
print(json.dumps(out["emulator"], indent=1))
