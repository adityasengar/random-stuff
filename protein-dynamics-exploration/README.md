# Generative protein dynamics: exploration

Experiments to choose a research direction. For a one-page summary of what was tried, what failed and what comes next, see `HANDOFF.md`. Experiments 1 to 16 use the same toy test bed; Experiment 17 moves to a real molecule (alanine dipeptide, described there). Experiments 18 to 23 use public tetrapeptide MD and no trained emulator; Experiment 24 scores MDGen.

- **"MD"**: overdamped Langevin dynamics in a 2D potential. Default is a three-well potential (slowest relaxation time about 89 to 92 time units depending on the read-out lag, second about 2.2; Exp 10 onward uses 92).
- **"Emulator"**: a small neural network trained to sample `x(t + lag)` given `x(t)`. Two classes: a mixture-density network and a flow-matching model.
- **Kinetics**: implied timescales from a grid Markov state model, same grid and lag for MD and emulator. "Ratio" means emulator timescale divided by MD timescale; 1.0 is correct.

Run `make_reference.py` first, then any experiment. Variants: `BETA=4 TAG=_hb` (high barrier), `POT=two_slow TAG=_2s` (two slow processes). Reference data files are not committed; regenerate them.

**Audit.** Experiments 9 to 15 were audited by three independent reviews; several comparisons were wrong and have been corrected in place. See the Audit section at the end. Experiment 16 is the high-barrier test redone after the audit; it supersedes every high-barrier number in Experiments 6, 12 and 15, whose reference timescale (4600) was about 20% too high.

**Correction.** An earlier version of Experiments 4, 5 and 6 dropped rarely visited grid cells too aggressively. That removed the barrier region and inflated the reference timescale (184 instead of 89 in Experiment 4). All numbers below are from reruns with the fix. The conclusions of those three experiments did not change; the numbers did.

## Exp 1: does a learned emulator get kinetics wrong?

Mixture-density emulator, two seeds per cell.

| Lag | 3k training pairs | 30k | 300k |
|---|---|---|---|
| 0.1 | 0.54, 0.66 | 0.68, 0.75 | 0.88, 0.92 |
| 1 | 0.76, 0.75 | 0.74, 0.73 | 0.96, 0.99 |
| 10 | 0.93, 1.10 | 0.97, 0.93 | 0.99, 1.01 |

Too fast in 16 of 18 runs. Caveat: larger training sets also got more optimisation steps here, and Exp 4 shows that under-training accounts for about half of the bias at 30k pairs.

## Exp 2: correct a biased emulator with a small MD budget (idea A)

Emulator ratio 0.73. Relative RMSE of the slowest timescale over 60 trials; budget = number of short MD bursts.

| Estimator | 1,000 bursts | 5,000 | 25,000 |
|---|---|---|---|
| Emulator only | 0.27 | 0.27 | 0.27 |
| MD only (row estimator) | 0.49 | 0.18 | 0.08 |
| Control variate / prediction-powered | 0.30 | 0.21 | 0.12 |
| Emulator as prior, weight 1 | 0.14 | 0.14 | 0.16 |
| Emulator as prior, weight 0.2 | 0.52 | 0.13 | 0.08 |
| Emulator-guided burst placement | 0.51 | 0.16 | 0.09 |
| Oracle burst placement | 0.51 | 0.16 | 0.07 |

The control-variate estimator does not beat plain MD beyond the smallest budget. The emulator as a prior helps at small budgets and needs its weight tuned.

## Exp 3: calibrate the emulator to one "experimental" number (idea B)

| Model | Slowest timescale | Second timescale | Held-out probe ACF at delay 5 |
|---|---|---|---|
| MD (truth) | 89.8 | 2.20 | 0.094 |
| Emulator | 65.9 | 2.09 | 0.077 |
| Maximum-caliber calibrated | 89.0 | 2.02 | 0.070 |
| Global time rescaling | 89.8 | 2.84 | 0.146 |

Minimal-change calibration fixes the slow timescale and barely moves the fast one. Time rescaling fixes the slow one and breaks the fast one.

## Exp 4: what drives the error, and do simple fixes work?

Lag 1, 30k pairs, three seeds. Single-step ratio, with the long-rollout ratio in brackets.

| Variant | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Mixture-density emulator, short training | 0.76 (0.73) | 0.73 (0.68) | 0.83 (0.82) |
| Same, 10x more optimisation steps | 0.93 (0.94) | 0.87 (0.84) | 0.96 (0.96) |
| Flow-matching emulator | 1.12 (1.23) | 1.04 (1.09) | 1.11 (1.22) |
| Loss re-weighted by density^-0.5 | 1.08 (1.16) | 0.87 (0.86) | 1.02 (1.03) |
| Loss re-weighted by density^-1 | 0.99 (1.13) | 0.61 (0.59) | 0.91 (0.89) |
| Training starts spread uniformly in space | 1.09 (1.09) | 1.33 (1.37) | 0.99 (1.07) |

- The direction of the error depends on the model class: mixture-density too fast, flow-matching too slow.
- About half of the mixture-density bias is under-training.
- For the flow model, long rollouts drift further from MD than single steps suggest.
- For the short-trained baseline (seed 0), the excess crossings come from starts near the barrier: 0.068 crossing probability from `x in [-0.6, -0.3)` against 0.024 for MD; deep in the well it is not inflated.
- The simple fixes are unreliable across seeds (0.61 to 1.33).

## Exp 5: does calibration transfer to an unmeasured process?

`POT=two_slow TAG=_2s`. Only the x process is "measured". Relaxation times, three seeds.

| Model | Measured x process | Held-out y process |
|---|---|---|
| MD (truth) | 26.8 | 9.9 |
| Emulator | 22.1, 22.9, 22.2 | 9.2, 8.9, 9.4 |
| Maximum-caliber calibrated | 26.8 | 9.3, 8.9, 9.4 |
| Global time rescaling | 26.8 | 11.0, 10.2, 11.1 |

Calibration fixes the measured process and leaves the unmeasured one at the emulator's value. Time rescaling overshoots it. A third variant (one global noise scale fitted to the probe) could not match the probe within the range tried.

## Exp 6: Exp 2 with a high barrier

`BETA=4 TAG=_hb`. Slowest timescale about 4,850; emulator ratio 0.32.

| Estimator | 1,000 bursts | 5,000 | 25,000 |
|---|---|---|---|
| Emulator only | 0.68 | 0.68 | 0.68 |
| Control variate / prediction-powered | 0.65 | 0.57 | 0.42 |
| Emulator as prior, weight 1 | 0.43 | 0.48 | 0.50 |
| Emulator as prior, weight 0.2 | 0.86 | 0.69 | 0.27 |
| Row estimators (best of three placements) | 1.99 | 4.27 | 0.93 |

25,000 bursts is about five relaxation times of MD. Only the weakly weighted prior gets below 30% error, and only at the largest budget. The row estimators are crude and unstable here.

## Exp 7: kinetics-aware training

Lag 1, 30k pairs, four seeds, 6,000 optimisation steps. The extra loss makes the emulator match the conditional mean of slow modes that were estimated from the same training pairs with classical TICA.

| Method | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Mean abs. log error |
|---|---|---|---|---|---|
| Classical estimate from the same pairs (no emulator) | 1.00 | 0.96 | 1.02 | 1.14 | 0.05 |
| Mixture-density emulator | 0.88 | 0.82 | 0.90 | 1.07 | 0.13 |
| Mixture-density + kinetic loss, weight 10 | 1.61 | 1.12 | 1.55 | 1.67 | 0.39 |
| Mixture-density + kinetic loss, weight 100 | 0.74 | 0.71 | 1.04 | 1.65 | 0.30 |
| Flow-matching emulator | 1.22 | 1.25 | 1.42 | 1.59 | 0.31 |
| Flow-matching + kinetic loss, weight 10 | 1.62 | 0.95 | 2.46 | 1.32 | 0.43 |
| Flow-matching + kinetic loss, weight 100 | 0.80 | 1.59 | 3.19 | 1.16 | 0.50 |

- A classical estimator on the same 30k pairs is 2.5 to 6 times more accurate on the slowest timescale than either emulator.
- The kinetic loss as implemented makes both emulators worse and more erratic.
- Held-out likelihood of the four plain mixture-density models spans only 0.002 nats while their ratios span 0.82 to 1.07.
- The flow model is worse here than in Exp 4 (fewer optimisation steps, 10 instead of 20 sampling steps), so its kinetics are sensitive to training and sampling budget.

## Exp 8: a MarS-FM-style "MSM emulator" in the toy

After Kapusniak et al., "MarS-FM" (arXiv 2509.24779). Training targets are resampled through a coarse Markov state model built from the training data (source state uniform, destination state drawn from the transition matrix, target frame uniform in the destination state). No state information at inference. Mixture-density emulator, four seeds; ratios for the slowest timescale.

| Seed | Fine-grid MSM (classical) | Coarse MSM, 3 wells | Emulator, 3 wells | Coarse MSM, 10 k-means | Emulator, 10 k-means |
|---|---|---|---|---|---|
| 0 | 1.01 | 0.86 | 0.60 | 0.87 | 0.71 |
| 1 | 0.97 | 0.81 | 0.51 | 0.84 | 0.67 |
| 2 | 1.03 | 0.86 | 0.58 | 0.91 | 0.71 |
| 3 | 1.15 | 0.92 | 0.60 | 0.96 | 0.76 |

- The coarse state model is itself 4 to 19% too fast at this lag.
- The emulator trained on its targets is faster still (0.51 to 0.76), and worse than the plain fixed-lag emulator of Exp 7 (0.82 to 1.07).
- Long rollouts agree with single steps to within 0.05.

This is my reimplementation of the training recipe in a 2D toy, not the authors' model. The paper targets exploration and equilibrium statistics on unseen proteins, which this toy does not test.

Checked later (28 Dec 2026) in the paper and the released code (`valence-labs/mars-fm`, `mars/data/dataset.py`): the transition matrices are symmetrised as `(P + P^T) / 2` after a reversible fit, as the appendix says. That flattens the state populations. This experiment did not symmetrise, so the published recipe distorts kinetics more than the version tested here. The paper's own check of dynamics is a correlation of per-torsion relaxation times with MD on tetrapeptides (appendix figure: 0.29 backbone and 0.31 side chain for MarS-FM, 0.77 and 0.99 for MDGen).

## Exp 9: emulator with an explicit kinetic layer

`POT=two_slow TAG=_2s`. The transition density is factorised as `p(y|x) = sum_j K(j|x) G(y|x,j)`: a kinetic layer `K` picks the destination state, a conditional generator `G` produces the landing position. Kinetics are measured on a regular grid that is independent of the k-means states the layer uses. 30k pairs, 6,000 optimisation steps, four seeds. Ratios to MD for the slow (29.2) and second (5.41) timescales.

| Model | Slow timescale, per seed | Second timescale, per seed | Mean abs. log error (slow / second) |
|---|---|---|---|
| Classical fine-grid MSM | 1.00, 1.00, 1.09, 1.01 | 1.01, 0.99, 1.03, 0.97 | 0.02 / 0.02 |
| Monolithic mixture-density | 0.90, 0.90, 0.94, 0.92 | 0.96, 0.94, 0.98, 0.93 | 0.09 / 0.05 |
| Monolithic flow-matching | 1.37, 1.47, 1.49, 1.37 | 1.33, 1.31, 1.41, 1.29 | 0.36 / 0.29 |
| Layer: lookup on 100 states + mixture-density generator | 0.93, 0.92, 1.00, 0.95 | 0.98, 0.95, 1.00, 0.94 | 0.05 / 0.03 |
| Layer: neural head on 10 states + mixture-density generator | 0.95, 0.97, 1.00, 0.97 | 0.99, 0.96, 1.01, 0.93 | 0.03 / 0.03 |
| Layer: neural head on 10 states + flow-matching generator | 0.95, 0.98, 1.02, 0.98 | 0.99, 0.98, 1.03, 0.96 | 0.03 / 0.03 |

Long rollouts: the factorised mixture-density model stays at 0.94 to 1.01 on the slow timescale; the factorised flow model drifts to 1.02 to 1.11; the monolithic flow model drifts to 1.51 to 1.70. The second timescale drifts too, to 0.90 (factorised mixture-density, one seed) and 1.11 (factorised flow, one seed).

Control demo: the lookup layer was tilted so that its own slow timescale should change by a chosen factor, and the emulator's output was then measured.

| Requested change | Predicted (slow / second) | Measured, four seeds (slow) | Measured (second) |
|---|---|---|---|
| x1.5 | 1.50 / 1.05 | 1.41, 1.43, 1.44, 1.41 | 1.05 to 1.06 |
| x0.67 | 0.67 / 0.90 | 0.68, 0.69, 0.70, 0.70 | 0.90 to 0.92 |

- With the kinetic layer, both generator classes have a mean absolute log error of about 3% on both timescales, close to the classical estimate. Single runs are off by up to 5% (slow) and 7% (second). The dependence on generator class seen in Exp 4 and 7 mostly disappears for single steps.
- Editing the layer changes the emulator's kinetics roughly as predicted, with a shortfall of 4 to 6% on the slow-down.
- The classical estimate is still at least as accurate. The factorised emulator only earns its keep where no per-system state model exists (unseen proteins), which this toy cannot test.

Audit notes: the factorised models got two trainings of 6,000 steps (layer and generator) against one for the monolithic models, and the lookup variant contains a classical 100-state model. Flow models here are sampled with 10 Euler steps; Exp 13 shows that too few steps alone makes a flow model read slow, so the monolithic flow row (1.37 to 1.49) is probably an integration artefact and was not rerun. Seed 3 was rerun separately after a crash and merged into the result file.

Prior art: the closest design is ProtWorld (arXiv 2612.18259, Dec 2026): learned state codes (12, trained with a variational score across proteins), a policy over future codes (a classifier trained by cross-entropy; no reversibility or lag consistency is enforced) and a conditional flow-matching generator, shared across proteins within one dataset. **Correction (28 Dec 2026, full text read):** an earlier version of this paragraph said ProtWorld has no kinetics evaluation. It has one: on the tetrapeptide test set its slowest implied timescale is 2.8 to 2.9 ns against 4.1 ns in MD (about 30% too fast), and on protein domains its rollouts leave the folded state about 50 ns late. Its generator reaches a requested rare state in 47% of attempts on tetrapeptides and 4% on domains, so "the generator follows the layer" (Exp 17) does not hold there. Related: Deep Generative MSMs (Wu et al., NeurIPS 2018), where the generator lands from the state alone, and MarS-FM, which generates between states of a per-protein Markov state model.

## Exp 10: kinetic layer trained on short lags, tested on a long timescale

Three-well system. Training pairs only at lags 0.1, 0.2 and 0.5 (100k pairs per lag, three seeds). Target: the slowest relaxation time, 92, which is 180 times the longest training lag. Values are estimate / 92.

Two versions of the layer share the same state network `chi(x)` (soft membership in K states):

- `exp10_rate_matrix_layer.py`: a reversible rate matrix `Q`, with every lag entering through `expm(Q * lag)`, trained by maximum likelihood of the transition density.
- `exp10b_variational_layer.py`: the same states trained with a variational (VAMP-2) score; rates are read from the transition matrix on the learned states.

| Estimator | Seed 0 | Seed 1 | Seed 2 | Mean abs. log error |
|---|---|---|---|---|
| Classical grid MSM, lag 0.5 | 0.89 | 1.07 | 0.92 | 0.09 |
| Classical grid MSM, lag 0.1 | 0.85 | 0.77 | 0.81 | 0.21 |
| Monolithic lag-conditioned emulator, rolled out 20 x 0.5 | 1.01 | 1.23 | 1.08 | 0.10 |
| Rate-matrix layer, likelihood, K=3 | 0.81 | 0.97 | 0.85 | 0.13 |
| Rate-matrix layer, likelihood, K=6 | 0.48 | 0.48 | 0.46 | 0.74 |
| Rate-matrix layer, likelihood, K=12 | 0.25 | 0.26 | 0.27 | 1.35 |
| Same, K=6, trained on lag 0.5 only | 0.48 | 0.50 | 0.50 | 0.71 |
| Variational layer, K=3, read at lag 0.1 | 1.02 | 0.93 | 0.97 | 0.04 |
| Variational layer, K=6, read at lag 0.1 | 1.06 | 0.94 | 1.02 | 0.05 |
| Variational layer, K=6, read at lag 0.5 | 0.91 | 1.10 | 0.94 | 0.09 |
| Variational layer, K=12, read at lag 0.1 | 0.81 | 0.71 | 0.69 | 0.30 |

- The likelihood-trained rate-matrix layer fails with 6 or 12 states and gets worse with more states. With 3 states (0.81, 0.97, 0.85) it is comparable to the classical estimates. Sharing rates across lags did not improve on the longest lag alone (0.48 with three lags against 0.50 with lag 0.5 only).
- The same states trained with a variational score on lags 0.1, 0.2 and 0.5 give 0.93 to 1.06 when read at lag 0.1, with 3 or 6 states. At lag 0.1 this is better than the 120-cell classical estimate (0.77 to 0.85) on all three seeds. Two limits: the read-out is on the training pairs, and the sampling noise of these data sets is about 10% (the layer read at lag 0.5 follows the classical lag-0.5 estimate seed for seed), so "5%" is at the noise floor.
- With 12 states the variational layer degrades (0.69 to 0.81 at lag 0.1). Not investigated.
- A monolithic lag-conditioned emulator rolled out from short steps is at 1.01 to 1.23 here; it is not far off in this toy.

Read-out note: the classical lag-0.1 row carries the grid's own short-lag error (MD itself reads 0.83 at lag 0.1 on this grid), while the rolled-out emulator is read at lag 10. The rolled-out emulator row used an unseeded random draw and is not exactly reproducible.

Prior art: soft states with a variational score are VAMPnets (2018); adding a reversible matrix is Mardt et al., "Deep learning Markov and Koopman models with physical constraints" (MSML 2020), trained with a variational score (VAMP-E) or maximum likelihood, per system and at a single lag. Fitting a reversible rate matrix by maximum likelihood from lagged counts on fixed states is McGibbon and Pande (2015). **Correction (28 Dec 2026):** an earlier version said a neural state assignment combined with a rate matrix was not found. It exists: Neural Markov Jump Processes (Seifner and Sanchez, ICML 2023, arXiv 2305.19744) fits a neural encoder with a time-homogeneous rate matrix, per system, including alanine dipeptide.

## Ideas from other next-step-prediction fields

Title-and-summary search of weather, climate, video, world-model and reinforcement-learning work, with a check for each idea on whether it has reached molecular dynamics.

| Source field | Idea | Examples | Status in molecular dynamics |
|---|---|---|---|
| Reinforcement learning | Predict the state after a random, geometrically distributed horizon; train by bootstrapping from one-step data | gamma-models (2020), Temporal Difference Flows (2025), TD-Drift (2026) | Not found as a generative emulator. The parts exist: n-step targets for these models (Wiltzer et al., ICML 2024); temporal-difference learning of committors and passage times from short MD trajectories (Strahan et al. 2023; Cheng and Weare, NeurIPS 2024); resolvent learning on alanine dipeptide (Kostic et al., ICML 2025); Kolmogorov-Chapman Maps (Nov 2026) bootstrap across lags from unordered samples plus the known force field (abstract only seen). Tested in Exp 11 to 13 and 16; no advantage over a multi-lag emulator |
| Climate | A stable low-dimensional model of slow aggregates drives the high-dimensional emulator | CasEm (2026), Cohesion (2025) | Loosely the same pattern as the kinetic layer (Exp 9); ProtWorld, Deep Generative MSMs. CasEm uses hand-chosen aggregates and includes an alanine dipeptide test |
| Chaotic-system emulation | Train or correct rollouts so long-run statistics are preserved | DySLIM (2024), Thermalizer (2025) | Partly: Boltzmann priors for ITO cover the equilibrium distribution and fit dynamic observables by interpolation; no emulator trained to preserve timescales was found |
| Video | Let the model choose when to predict: jump to the next predictable frame | Time-agnostic prediction (2019), Adaptive skip intervals (2018); SUNTA (2026) is related but chunks video by surprise | Not found as a learned generative emulator. The counting version is classical core-set / milestoning rate estimation, tested in Exp 15 |
| Weather | Train one-pass ensemble generators with proper scoring rules instead of diffusion | CRPS-LAM (2025), a one-step scoring-rule forecaster (2026) | Energy distance was used in Deep Generative MSMs (2018); no recent scoring-rule MD emulator found. Tested in Exp 14 |
| Weather | Assimilate sparse observations into generated trajectories | Score-based data assimilation (2023), CRPS-Var (2026) | Not found for generative emulators. Non-generative use of time-resolved data is established (dynamic augmented Markov models, time-resolved scattering reweighting, Maximum Caliber) |

## Exp 11: geometric-horizon emulator trained by bootstrapping

Three-well system. Only one-step pairs at lag 0.1 are used (100k pairs, three seeds), except for the last row. The model learns where the system is after a geometrically distributed number of steps, with mean horizon `1 / (1 - gamma)` steps. The slow timescale is read from the model's own eigenvalue and mapped back. Values are estimate / 92.

| Model | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Classical grid MSM, lag 0.1 | 0.84 | 0.90 | 0.84 |
| Plain one-step emulator | 0.75 | 0.81 | 0.74 |
| Bootstrapped, gamma 0.9 (mean horizon 1 time unit), 20k steps | 1.02 | 1.01 | 0.88 |
| Bootstrapped, gamma 0.99 (mean horizon 10), 20k steps | 0.51 | 0.50 | 0.45 |
| Bootstrapped, gamma 0.99, 80k steps | 1.11 | 1.24 | not run |
| Same model trained directly on long-trajectory pairs, gamma 0.99 | 0.99 | 0.98 | 0.99 |

- Trained directly on long-horizon data, the geometric-horizon model gives 0.98 to 0.99. This row saw pairs up to 250 time units apart, the other rows only lag-0.1 pairs, so it shows the model class can represent the answer, not that it beats anything.
- Bootstrapped from one-step pairs at a short horizon it looked better than the plain one-step emulator trained on the same pairs. **Correction (Exp 12):** most of that gap is a read-out artefact. Reading any model on the grid at lag 0.1 carries the grid's own error (MD itself reads 0.83 that way); rolled out and read at lag 10 the plain emulator gives 0.88 to 0.95.
- Bootstrapped at a long horizon the answer moves from about 0.5 to about 1.2 with training length. Exp 12 reruns with a constant learning rate rise steadily to about 1.0, so this is slow convergence plus a schedule effect, not shown instability.
- Audit notes: the first two rows are lag-0.1 read-outs and carry the short-lag grid error. The gamma 0.9 row was not reproduced: the Exp 12 reruns of that setting (`exp12_runs/three_g0.9_n1_s*`) end at 0.92, 0.85, 0.93, and with 10-step bursts at 1.06, 1.00, 1.00.
- Read-out check on true geometric-horizon data: 0.95 (gamma 0.9) and 0.99 (gamma 0.99).

## Exp 12: multi-step targets for the bootstrapped geometric-horizon emulator

Training data are bursts of n steps (step 0.1). For a source frame inside a burst, the target is a real later frame when the sampled horizon ends inside the burst, and otherwise a sample from the slowly updated model at the burst's last frame. This n-step target is not new: it is the one in Wiltzer et al., "A Distributional Analogue to the Successor Representation" (ICML 2024), who also report that it stabilises long horizons. Constant learning rate; the slowly updated model is evaluated at four checkpoints. Values are estimate / MD reference for the slow timescale. Per-run files are in `exp12_runs/` and `exp12c_runs/`.

**This section was rewritten after an audit.** The first version compared the geometric-horizon model against handicapped baselines and concluded it was the most accurate entry at the high barrier. Three things were wrong:

1. The classical baseline used only the first and last frame of each burst, and dropped cells with fewer than five starts. The corrected row uses every pair of frames 10 steps apart inside the same bursts (`exp12c_classical_allpairs.py`).
2. On the two easy systems the emulator baselines were trained for 30k steps against 100k for the geometric-horizon model, and the multi-lag emulator almost never saw its longest lag (probability 1/n^2). The corrected rows use 100k steps and lags drawn uniformly (`exp12b_rollout_baseline.py` with `BASE_STEPS=100000 LAG_UNIFORM=1`).
3. At the high barrier the read-out dropped rarely visited cells, including the barrier, which biases different read-outs by different amounts (table below).

Read-out note: MD read on the same grid gives 0.83 at lag 0.1 and 0.99 at lag 10, so models are compared at a long read-out (rolled out to 100 steps, or through the geometric horizon). The classical row is read at lag 1 time unit, where MD reads 0.97.

**Three-well (reference 92), 200k transitions, mean horizon 100 steps (gamma 0.99), seeds 0, 1, 2**

| Model | 1-step data | 10-step bursts | 50-step bursts |
|---|---|---|---|
| Classical grid model, all pairs 10 steps apart | not possible (lag-1 read: 0.71, 0.77, 0.88) | 1.00, 1.04, 1.02 | 1.18, 0.96, 1.03 |
| One-step emulator, rolled out 100 steps | 0.88, 0.95, 0.93 (30k steps) | 1.08, 0.97, 1.01 | 1.10, 0.94, 0.94 |
| Multi-lag emulator, rolled out to 100 steps | n/a | 0.96, 0.93, 0.98 | 1.22, 0.95, 0.97 |
| Geometric-horizon, final checkpoint | 1.02, 0.89, 0.99 | 1.02, 1.04, 1.04 | 1.15, 0.97, 0.99 |
| MD itself through the same read-outs | 0.99 (lag 100), 0.99 (geometric) | same | same |

First-version numbers for comparison: classical from end points 0.71, 0.77, 0.88 / 1.03, 1.10, 1.06 / 1.54, 1.13, 1.16; one-step emulator at 30k steps on 10-step bursts 1.04, 0.93, 0.99; multi-lag emulator at 30k steps with skewed lags 1.14, 1.07, 1.09.

Checkpoints of the geometric-horizon model at 12.5k, 25k, 50k and 100k steps:

| Data | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| 1-step data | 0.35, 0.54, 0.91, 1.02 | 0.38, 0.54, 0.74, 0.89 | 0.31, 0.46, 0.79, 0.99 |
| 10-step bursts | 1.01, 0.96, 1.00, 1.02 | 0.96, 0.96, 0.94, 1.04 | 0.92, 0.93, 0.99, 1.04 |
| 50-step bursts | 1.09, 1.12, 1.14, 1.15 | 0.95, 0.92, 0.93, 0.97 | 0.94, 0.96, 0.98, 0.99 |

A run three times longer on 10-step bursts (one run, another data draw) gave 0.98, 1.02, 1.06, 1.06. With a mean horizon of 10 steps (gamma 0.9) the final values are 0.92, 0.85, 0.93 with 1-step data and 1.06, 1.00, 1.00 with 10-step bursts.

**Two-slow-process system (reference 29.2 / 5.41), gamma 0.99, slow / second, seeds 0, 1, 2**

| Model | 10-step bursts | 50-step bursts |
|---|---|---|
| Classical grid model, all pairs 10 steps apart | 1.12/1.01, 1.05/1.04, 0.99/1.01 | 1.00/1.00, 1.03/0.97, 0.97/1.00 |
| One-step emulator, rolled out 100 steps | 1.08/1.03, 1.03/1.04, 0.98/1.01 | 0.97/1.03, 0.98/0.99, 1.00/1.00 |
| Multi-lag emulator, rolled out to 100 steps | 1.14/1.01, 1.05/1.04, 0.99/1.03 | 1.06/1.04, 1.03/1.05, 1.00/1.01 |
| Geometric-horizon, final checkpoint | 1.14/1.06, 1.07/0.98, 0.93/0.99 | 1.01/1.03, 0.97/1.05, 1.02/1.00 |
| MD itself read at lag 100 | 1.04/1.02 | same |

**High barrier (BETA=4): no valid ranking**

First-version numbers, kept for the record (4M transitions, seeds 0 and 1, divided by 4600):

| Model | 10-step bursts | 50-step bursts |
|---|---|---|
| Classical, end points only | 0.88, 0.94 | 1.34, 1.46 |
| Classical, all pairs 10 steps apart (added) | 0.84, 0.92 | 0.91, 1.11 |
| One-step emulator, rolled out 100 steps (100k training steps) | 0.56, 0.71 | not run |
| Multi-lag emulator, rolled out to 100 steps (100k training steps, skewed lags) | 1.07, 1.17 | 1.16, 1.83 |
| Geometric-horizon, mean horizon 100 steps | 0.89, 0.77 | not run |
| Geometric-horizon, mean horizon 1000 steps | 0.86, 0.73 | 1.06, 1.04 |

Checkpoints of the geometric-horizon runs: mean horizon 100, 10-step bursts 0.24, 0.95, 1.45, 0.89; 0.25, 0.88, 1.11, 0.77; mean horizon 1000, 10-step bursts 0.09, 0.15, 0.31, 0.86; 0.11, 0.17, 0.32, 0.73; mean horizon 1000, 50-step bursts 0.40, 1.05, 1.07, 1.06; 0.46, 1.03, 1.19, 1.04.

Why these cannot be ranked:

- The read-out mask keeps 43 of 92 visited cells at this barrier. MD itself, on all 12M reference frames, divided by 4600:

| Read-out | All cells | With the mask used above |
|---|---|---|
| Lag 10 steps | 0.94 | 1.47 |
| Lag 100 steps (rolled-out rows) | 0.97 | 1.06 |
| Geometric, mean horizon 100 (two independent estimates) | 0.94, 0.97 | 1.01, 1.05 |
| Geometric, mean horizon 1000 (auditor's estimate) | 0.95 | 0.96 |

  So the rolled-out rows are inflated by about 9%, the mean-horizon-100 rows by about 7%, and the mean-horizon-1000 rows by about 1%. The reference of 4600 is itself 3 to 6% above the all-cell values.
- The whole reference holds about 130 to 140 well-to-well crossings, and each 4M-transition training set about 20 complete ones inside its bursts (Exp 15 counts). The two seeds share roughly 30% of their frames. The all-pairs classical estimate moves by 20% between seeds.
- The mean horizon and burst length of the best geometric-horizon entry were picked after three other settings on the same seeds gave 0.73 to 0.89.

What survives at the high barrier: the one-step emulator rolled out 100 steps reads 0.56 and 0.71 where MD reads 1.06 to 1.12 through the same masked read-out, so it relaxes 1.5 to 2 times too fast. It had the same 100k training steps as the geometric-horizon model. Two seeds.

**Conclusions**

- On the two easy systems every properly built method agrees with every other to within the data noise of about 10%: classical all-pairs, one-step rollout, multi-lag rollout and geometric-horizon. On three-well 50-step bursts all four follow the same seed pattern (high on seed 0, near 1 on seeds 1 and 2). The geometric-horizon model is not more accurate than the baselines, including a plain classical model.
- Multi-step targets speed up convergence: with 10-step bursts the estimate is within about 10% from the first checkpoint, against the last checkpoint with 1-step data. Between checkpoints it still moves by 5 to 10%. One-step bootstrapping was slow here, not unstable.
- A long-horizon sample from the mixture-density geometric-horizon model costs one model call. The horizon is random, so it is not a fixed-lag sample or a trajectory; a multi-lag emulator at lag n is also one call. Training costs more per step (an extra sample from the slowly updated model).
- The high-barrier question (does a long horizon help where rollouts fail?) could not be answered from these runs. It was rerun properly in Exp 16: the answer is no.
- Run settings (`BASE_STEPS`, `TRANS`, `TREF`) were not stored in the first-version result files; the high-barrier runs used `BASE_STEPS=100000 TRANS=4000000 TREF=4600`. High-barrier files also contain 21739 for some lag-1 read-outs; that is a clipping sentinel for a disconnected count matrix, not a result.

## Exp 13: geometric-horizon emulator in flow-matching form

Three-well, 10-step bursts, 200k transitions, mean horizon 100 steps, 60k training steps, two seeds. Values are estimate / 92. Per-run files in `exp13_runs/`.

A flow model is sampled by integrating its velocity field in a number of Euler steps. That number turned out to matter twice: for reading the model, and for drawing bootstrapped targets during training.

**Final model, read with different numbers of Euler steps (seed 0, seed 1)**

| Training | 8 steps | 20 steps | 50 steps | 100 steps |
|---|---|---|---|---|
| Direct, on true long-horizon pairs (needs long trajectories) | 1.36, 1.35 | 1.08, 1.08 | 1.00, 0.99 | 0.96, 0.97 |
| Bootstrapped, target = velocity field of the slowly updated model (TD2), points placed with 8 steps | 1.32, 1.36 | 1.04, 1.07 | 0.97, 1.00 | 0.93, 0.95 |
| Bootstrapped, target = finished sample drawn with 8 steps | not read | 8.37, 8.68 | not read | not read |
| Bootstrapped, target = finished sample drawn with 40 steps | 3.48, 4.29 | 2.66, 3.16 | 2.42, 2.89 | 2.27, 2.74 |

Checkpoints at 15k, 30k, 60k steps, read with 20 Euler steps: direct 1.08, 1.06, 1.08 and 1.15, 1.10, 1.08; velocity bootstrapping 0.94, 1.04, 1.05 and 0.91, 1.03, 1.08; sample bootstrapping with 8 steps 9.22, 9.30, 8.37 and 7.97, 8.08, 8.68; with 40 steps 4.19, 2.94, 2.67 and 3.86, 2.56, 3.25.

- Bootstrapping the velocity field tracks the directly trained model to within about 3% at every read-out, on two seeds and one setting. It is still rising slightly at the last checkpoint.
- Bootstrapping finished samples is 2.3 to 2.7 times too slow even when the targets are drawn with 40 Euler steps. The factor of about 9 in the first write-up was mostly the coarse 8-step sampler: sample bootstrapping feeds the sampler's own error back into the targets, and at this setting 95% of targets are bootstrapped, which amplifies a small per-sample loss many times. Velocity bootstrapping does not feed integration error back.
- The same sample bootstrapping works for the mixture-density model in Exp 12, which samples exactly. So the failure belongs to "finished samples from an approximate sampler", not to sample bootstrapping as such.
- The read-out depends on the Euler steps: 1.35 with 8, 1.08 with 20, 0.96 with 100. The first write-up's "flow models sit 5 to 9% slow" was this artefact. The "flow emulators relax too slowly" findings in Exp 4, 7 and 9 used 10 to 20 Euler steps and are probably the same artefact; they were not rerun.
- Read with 100 steps the flow models are 3 to 7% fast, where true geometric-horizon data read 0.99 through the same read-out.

## Exp 14: one-pass generator trained with the energy score

Same setting. Generator `y = x + net(x, noise)`, 8 samples per source. Per-run files in `exp14_runs/`.

| Training | Seed 0 | Seed 1 |
|---|---|---|
| Direct, on true long-horizon pairs | 1.55, 1.37, 1.05 | 1.47, 1.24, 1.07 |
| Bootstrapped on 10-step bursts | 2.86, 2.16, 2.40 | 2.18, 2.23, 1.86 |

- Trained directly it reaches about 1.05 at the end of training but is still falling steeply (1.37 to 1.05 and 1.24 to 1.07 over the last two checkpoints), so it is not converged.
- Bootstrapped it is about twice too slow (2.40, 1.86) and does not settle. This is the same amplification as in Exp 13: a generator that is 5 to 7% off when trained directly is expected to be about twice off when 95% of its targets are its own samples. Not usable as is; whether a converged generator would bootstrap well is untested.
- Two seeds, one setting, batch 512.

## Exp 15: event-based jump model

Kinetics by counting core-to-core events over time at risk (classical core-set / milestoning rate estimation), the best case for an event-based emulator (no network error). Cores are found from the training frames. Three seeds; slow timescale ratio (slow / second for the two-slow system). Per-run files in `exp15_runs/`; the first run, with the settings the audit corrected, is kept in `exp15_runs_first/`.

Rows:

- **Jump model, basin start label**: frames before a burst first touches a core take the label of the basin they sit in. This is what bursts alone allow.
- **Jump model, true start label**: those frames take the last core actually visited, read from the long trajectory the burst was cut from. A diagnostic, not available from bursts.
- **Classical, all pairs**: grid model from every pair of frames 10 steps apart inside the same bursts (`exp12c_classical_allpairs.py`).

| System | Model | 10-step bursts | 50-step bursts | 200-step bursts |
|---|---|---|---|---|
| Three-well | Jump model, basin start label | 1.31, 1.32, 1.36 | 1.23, 1.02, 1.09 | 1.01, 0.99, 1.01 |
| Three-well | Jump model, true start label | 1.04, 0.96, 0.93 | 1.08, 0.99, 1.02 | 0.99, 0.98, 0.96 |
| Three-well | Classical, all pairs | 1.00, 1.04, 1.02 | 1.18, 0.96, 1.03 | 0.98, 0.95, 1.00 |
| Two-slow | Jump model, basin start label | 1.57/1.61, 1.56/1.70, 1.54/1.60 | 1.14/1.20, 1.15/1.20, 1.08/1.21 | 1.06/1.17, 1.05/1.17, 1.09/1.13 |
| Two-slow | Jump model, true start label | 1.08/1.15, 1.00/1.19, 1.05/1.17 | 1.06/1.13, 1.06/1.13, 0.99/1.15 | 1.04/1.15, 1.03/1.16, 1.07/1.12 |
| Two-slow | Classical, all pairs | 1.12/1.01, 1.05/1.04, 0.99/1.01 | 1.00/1.00, 1.03/0.97, 0.97/1.00 | 0.98/0.99, 1.03/1.01, 1.03/0.97 |
| High barrier | Jump model, basin start label | 1.09, 1.28, 2.00 | 1.09, 1.33, 1.04 | 0.89, 1.21, 1.04 |
| High barrier | Jump model, true start label | 0.75, 0.87, 1.36 | 1.02, 1.17, 0.93 | 0.87, 1.20, 1.02 |
| High barrier | Classical, all pairs | 0.84, 0.92, 1.32 | 0.91, 1.11, 0.98 | 0.84, 1.21, 0.97 |

- The jump model is not more accurate than a classical model built from all pairs in the same bursts. On the three-well system with 200-step bursts the two tie; on the two-slow system the jump model is worse, with the second timescale 12 to 17% slow even with true labels.
- With short bursts and basin start labels it is 1.3 to 2.0 times too slow. The cause is the start label: a crossing already under way when the burst starts is assigned to the wrong side. With true start labels the 10-step three-well result is 0.93 to 1.04.
- At the high barrier all three rows move together seed by seed (for example 0.89, 1.21, 1.04 against 0.84, 1.21, 0.97), so the spread there is data noise.
- It needs state definitions, which is the part that does not transfer across proteins without a learned lens (ProtWorld).

Audit corrections to the first run: (1) the classical row used only the first and last frame of each burst and dropped cells with fewer than five starts, which made it look worse (for example 1.12, 1.01, 1.19 on three-well 200-step bursts, and a meaningless 2.5 to 2.8 on the two-slow second timescale); (2) the core finder dropped peaks below 1e-3 of the maximum, which lost the third well at the high barrier and roughly doubled the error there (2.07, 2.29, 4.83 at 10 steps); the cut is now 1e-5, which finds a few spurious small cores on the three-well system without changing the slow timescale; (3) the first write-up said the slow bias came from crossings not completing inside a burst; those are handled by the time-at-risk denominator, and the start label is the cause.

## Exp 16: high-barrier comparison, redone

`BETA=4`, three-well potential. This is the test the audit asked for: does a long-horizon model help where the barrier is high? Scripts: `exp16_calibrate.py` (reference), `exp16_high_barrier.py` (one run per burst length and seed), `exp16_summary.py` (tables). Per-run files in `exp16_runs/`, reference values in `exp16_calib.json`.

**Reference.** The slow timescale was computed from the Fokker-Planck operator on a fine grid: 3823 time units (second: 5.3). The value of 4600 used in Exp 6, 12 and 15 came from a short trajectory and was about 20% too high. Four independent MD runs of 40M time units each were then passed through every read-out used below:

| Read-out | MD reads | Four runs separately |
|---|---|---|
| Grid, lag 1 step | 2676 | 2652 to 2710 |
| Grid, lag 10 steps | 3591 | 3539 to 3648 |
| Grid, lag 100 steps | 3718 | 3657 to 3798 |
| Grid, lag 1000 steps | 3732 | 3655 to 3824 |
| Geometric, mean horizon 100 steps | 3757 | 3632 to 3862 |
| Geometric, mean horizon 1000 steps | 3737 | 3603 to 3838 |

Every number below is an estimate divided by the MD value for the same read-out, so read-out bias cancels. The reference itself is good to about 2 to 3%.

**Design, fixed before running.** 4M transitions per data set (400,000 time units, about 100 relaxation times), cut into 10-step or 50-step bursts. Each seed and burst length has its own freshly simulated bursts started from independent equilibrium draws. 1M independent evaluation starts; no cells are dropped. Five seeds. Baselines train for 100k steps and the multi-lag emulator sees every lag equally often. The geometric-horizon model is the mixture-density version of Exp 12 with mean horizon 100 and 1000 steps; the main comparison is its 100k-step checkpoint against the classical estimate and the multi-lag emulator, with 200k steps reported separately.

**10-step bursts** (19 to 36 bursts per data set touch both side wells)

| Method | Seeds 0 to 4 | Mean | Mean abs. log error |
|---|---|---|---|
| Classical grid model, all pairs at lag 10 | 1.03, 1.11, 1.12, 0.97, 1.10 | 1.07 | 0.07 |
| One-step emulator, rolled out 100 steps | 0.63, 0.78, 0.75, 0.74, 0.66 | 0.71 | 0.34 |
| Multi-lag emulator, rolled out to 100 steps | 1.04, 1.12, 1.33, 0.97, 1.05 | 1.10 | 0.10 |
| Multi-lag emulator, rolled out to 1000 steps | 1.09, 1.11, 1.28, 1.01, 1.02 | 1.10 | 0.09 |
| Geometric-horizon, mean 100, 100k steps | 1.20, 0.79, 1.04, 0.68, 0.78 | 0.90 | 0.22 |
| Geometric-horizon, mean 100, 200k steps | 0.86, 0.88, 1.02, 0.75, 0.84 | 0.87 | 0.15 |
| Geometric-horizon, mean 1000, 100k steps | 0.67, 0.50, 0.52, 0.53, 0.54 | 0.55 | 0.60 |
| Geometric-horizon, mean 1000, 200k steps | 1.44, 1.22, 1.03, 0.94, 1.35 | 1.19 | 0.19 |

**50-step bursts** (56 to 72 bursts touch both side wells)

| Method | Seeds 0 to 4 | Mean | Mean abs. log error |
|---|---|---|---|
| Classical grid model, all pairs at lag 10 | 1.05, 0.88, 0.88, 1.25, 0.97 | 1.00 | 0.11 |
| One-step emulator, rolled out 100 steps | 0.71, 0.63, 0.72, 0.86, 0.70 | 0.72 | 0.33 |
| Multi-lag emulator, rolled out to 100 steps | 1.15, 0.87, 0.90, 1.29, 0.98 | 1.04 | 0.13 |
| Multi-lag emulator, rolled out to 1000 steps | 1.12, 0.87, 0.86, 1.21, 0.92 | 1.00 | 0.14 |
| Geometric-horizon, mean 100, 100k steps | 0.87, 0.76, 0.80, 0.83, 0.83 | 0.82 | 0.20 |
| Geometric-horizon, mean 100, 200k steps | 0.84, 0.88, 0.90, 0.91, 0.84 | 0.88 | 0.13 |
| Geometric-horizon, mean 1000, 100k steps | 1.12, 0.93, 0.92, 0.83, 0.88 | 0.94 | 0.12 |
| Geometric-horizon, mean 1000, 200k steps | 1.01, 0.86, 0.99, 0.97, 0.92 | 0.95 | 0.06 |

Checkpoints of the geometric-horizon model every 25k steps, seed 0 (the other seeds are similar; `exp16_summary.py` prints all):

| Setting | 25k | 50k | 75k | 100k | 125k | 150k | 175k | 200k |
|---|---|---|---|---|---|---|---|---|
| 10-step bursts, mean 100 | 0.97 | 0.97 | 0.94 | 1.20 | 1.14 | 0.94 | 0.81 | 0.86 |
| 10-step bursts, mean 1000 | 0.10 | 0.21 | 0.38 | 0.67 | 1.06 | 1.12 | 1.36 | 1.44 |
| 50-step bursts, mean 100 | 0.71 | 0.80 | 0.76 | 0.87 | 0.91 | 0.81 | 0.85 | 0.84 |
| 50-step bursts, mean 1000 | 0.74 | 1.15 | 1.12 | 1.12 | 0.95 | 1.09 | 0.87 | 1.01 |

**Findings**

- **The geometric-horizon model does not beat the baselines.** In the comparison fixed beforehand (100k steps) it is worse than the classical estimate and the multi-lag emulator in three of four settings (error 0.20 to 0.60 against 0.07 to 0.14) and level in the fourth (0.12 against 0.11 and 0.13).
- With twice the training, one setting has the lowest error in the table: mean horizon 1000 on 50-step bursts, 0.06 against 0.11 for the classical estimate. That is not a result to build on: it is one of eight geometric-horizon rows and not the checkpoint chosen beforehand, it is closer than the classical estimate on three of five seeds, and single runs move by about 10% between the last checkpoints (0.87 to 1.01 on seed 0).
- With mean horizon 100 the model is 10 to 18% fast on average at both checkpoints. With mean horizon 1000 on 10-step bursts it has not converged at 200k steps: it climbs from 0.10 through 1.0, is still rising on all five seeds, and has already reached 1.2 to 1.4 on three.
- The geometric-horizon values vary less between seeds than the classical ones on 50-step bursts (0.84 to 0.91 against 0.88 to 1.25). This is probably not lower estimation noise: the first checkpoint is 0.70 to 0.72 on all five seeds and the curves rise together, so the value tracks training progress more than the data.
- **The one-step emulator is 1.2 to 1.6 times too fast on all ten data sets** (0.63 to 0.86), with the same 100k training steps as the others. This is the solid high-barrier result, and it now rests on independent data and an unbiased read-out.
- **The multi-lag emulator does not degrade with rollout length.** Rolled out to 1000 steps it reads the same as at 100 steps and follows the classical estimate seed by seed (for example 1.15, 0.87, 0.90, 1.29, 0.98 against 1.05, 0.88, 0.88, 1.25, 0.97). So the failure of rollouts at a high barrier belongs to the one-step emulator, not to rollouts as such, and training on several lags already removes it.
- The classical grid model from all pairs is as accurate as anything here (0.07 and 0.11). Its seed-to-seed spread of 10 to 15% is the data noise of 4M transitions.
- Cost: a training step took about the same time for the geometric-horizon model as for the multi-lag emulator (roughly 9 minutes per 100k steps on one core), so the 200k-step rows had twice the training budget of the baselines.

**Conclusion.** At a high barrier, with a correct reference, independent data and five seeds, the geometric-horizon emulator shows no measured advantage over a multi-lag emulator or a classical model, and it is harder to train. Together with the novelty review (known parts, new field) this removes it as a headline method.

## Exp 17: a real molecule (alanine dipeptide)

First test outside the 2D toys. Everything is in `ala2/`. Tables: `python exp17_summary.py`.

**Test bed.** Alanine dipeptide (22 atoms), Amber ff99SB-ILDN with OBC2 implicit solvent, 300 K, Langevin dynamics (friction 1/ps, 2 fs step, hydrogen mass 3 amu, no constraints), frames every 1 ps. OpenMM was too slow on this machine, so the simulator is our own (`ff.py`, `nbsim.py`): energies and forces agree with OpenMM's reference platform to 2e-6 kJ/mol and 6e-6 kJ/mol/nm, and it runs about 1 microsecond per hour on four cores.

- **Target.** The slowest process is leaving the rare left-handed region (phi > 0, 2.2% of equilibrium). Second process: about 21 ps.
- **Stratified starts.** Equilibrium sampling would see almost no exits, so most walkers start with phi > 0 (384 of 512 in the training sets, 448 of 512 in the reference runs, drawn from a reweighted pool, `equil.py`). Counts are therefore not symmetrised: all timescales come from row-normalised transition matrices on an 18 x 18 torsion grid.
- **Data.** Per seed: 512 walkers of 400 ps (205 ns, 68 to 75 exits). Emulators see it as bursts of 10 or 50 frames.
- **Reference.** Four runs of 512 walkers and 1 ns each, 719 exits in total. MD reads 2171, 2181, 2188 and 2148 ps at lags 1, 10, 50 and 500 ps; the four runs separately give 1976 to 2425 ps at lag 10. Reference error is about 4%. Emulators are read from 30,000 fixed starts taken from the first reference run.
- **Models.** Flow matching on 31 internal coordinates of the 10 heavy atoms (bonds, angles, torsions as sine and cosine), a 256 x 3 network, 60,000 steps, 25 midpoint steps when sampling. Kinetic layer: a classifier of the same size over 36 coarse torsion states (60-degree cells), 20,000 steps, with the flow conditioned on the chosen state.

Every number is an estimate divided by what MD reads at the same lag. Above 1 means too slow.

**Main comparison** (`exp17_ala2.py`, five seeds)

| Method | Seeds 0 to 4 | Mean | Mean abs. log error |
|---|---|---|---|
| Classical grid model, lag 10 ps inside 10-frame bursts | 1.02, 0.95, 1.00, 0.95, 1.05 | 1.00 | 0.03 |
| Classical grid model, lag 10 ps inside 50-frame bursts | 1.00, 1.01, 1.10, 0.96, 1.14 | 1.04 | 0.05 |
| One-step flow (1 ps), rolled out 50 steps | 40, 16, 54, 17, 80 | 41 | 3.5 |
| One-step flow with kinetic layer, rolled out 50 steps | 0.56, 0.52, 0.57, 0.49, 0.54 | 0.54 | 0.63 |
| Multi-lag flow, 10-frame bursts, read at 50 ps | 1.71, 2.14, 2.83, 1.44, 2.38 | 2.10 | 0.71 |
| the same, read at 500 ps | 1.70, 2.19, 2.44, 1.67, 2.60 | 2.12 | 0.74 |
| Multi-lag flow with kinetic layer, 10-frame bursts, 50 ps | 1.27, 1.11, 1.42, 1.16, 1.27 | 1.24 | 0.21 |
| the same, read at 500 ps | 1.25, 1.06, 1.48, 1.20, 1.32 | 1.26 | 0.23 |
| Multi-lag flow, 50-frame bursts, read at 50 ps | 1.52, 1.33, 1.84, 1.52, (1.65) | 1.55 | 0.43 |
| the same, read at 500 ps | 1.49, 1.37, 1.84, 1.35, 1.52 | 1.51 | 0.41 |
| Multi-lag flow with kinetic layer, 50-frame bursts, 50 ps | 1.43, 1.29, 1.45, 1.17, 1.70 | 1.41 | 0.34 |
| the same, read at 500 ps | 1.47, 1.32, 1.53, 1.28, 1.74 | 1.47 | 0.38 |

The value in brackets: on seed 4 one generated frame stayed in a rarely visited cell, which put a spurious eigenvalue at 1 and pushed the real one to second place (3610 ps, ratio 1.65). The mean and error of that row use the other four seeds. `its_rows` now drops closed sets of cells holding under 1% of the counts; MD and classical values are unchanged by this, and Exp 17b reran the model.

- The second timescale at 50 ps is right for the classical model (0.98) and close for the emulators (1.04 to 1.13 on average), except the plain flow on 50-frame bursts (1.04 to 2.14 on four seeds). At 500 ps it cannot be read: MD itself reads 130 ps for the 21 ps process.
- Generated frames have the right bond-length spread in every row (1.00).
- **Sampler accuracy is not the cause.** The 50-frame flow on seed 0 reads 1.56, 1.52, 1.55 and 1.45 with 10, 25, 50 and 100 midpoint steps.
- **Ignoring momentum is not the cause.** MD with all velocities redrawn every 1 ps, which is what a perfect one-step emulator would produce, reads 0.96, 0.98, 0.97 and 1.00 of the reference at lags 1, 10, 50 and 100 ps (`RESAMPLE=1 gen_data.py`, one run of 512 ns, 188 exits). The one-step flow's factor of 41 is learning error.
- **Control.** Halving the kinetic layer's odds of leaving the left-handed region lengthened its timescale by 1.41 to 1.64 on the five seeds, not 2. Probably this is because an overfitted classifier puts its exit probability on few, confident starts, which a change of odds barely moves; not checked.

**Where the exits go** (`exp17_diag.py`, seed 0, 50-frame bursts, one emulator step, no chaining). Probability of having left the left-handed region: MD 0.0046 after 10 ps and 0.0223 after 50 ps; the training bursts contain 519 and 61 such pairs and give the same fractions.

| Classifier | Predicted exit, 10 ps | Predicted exit, 50 ps | Held-out log-loss, 50 ps | Training log-loss |
|---|---|---|---|---|
| 256 x 3, 1,000 steps | 0.0037 | 0.0202 | 1.69 | 1.62 |
| 256 x 3, 3,000 steps | 0.0042 | 0.0210 | 1.69 | 1.62 |
| 256 x 3, 20,000 steps (as above) | 0.0045 | 0.0174 | 1.94 | 1.55 |
| 256 x 3, 60,000 steps | 0.0045 | 0.0187 | 4.44 | 1.38 |
| 64 x 2, 20,000 steps | 0.0045 | 0.0215 | 1.69 | 1.61 |

- The classifier overfits at the longest lag, where a 50-frame burst gives one pair, and then predicts about 20% too few exits.
- The generator follows the classifier: here and on all five seeds of Exp 17b, no generated frame left the region unless the classifier chose a state outside it, and 91% of frames landed in the chosen coarse state (100% after redrawing the rest, Exp 17b). The emulator's exit fraction equals the classifier's.
- The plain flow produces 0.0086 exits at 10 ps (1.9 times too many) and 0.0167 at 50 ps (25% too few) in a single step.

**Exp 17b: validation and early stopping** (`exp17b_ala2.py`). Every tenth walker held out. Classifier at constant learning rate, checkpoint every 500 steps, the one with the lowest held-out log-loss kept (it chose 1,000 to 3,500 steps). Plain flow read along its training.

| Method, read at 50 ps | Seeds 0 to 4 | Mean | Mean abs. log error |
|---|---|---|---|
| Kinetic layer, 10-frame bursts, 20,000 steps | 1.23, 0.93, 1.21, 1.20, 1.19 | 1.15 | 0.16 |
| Kinetic layer, 10-frame bursts, early-stopped | 0.94, 0.55, 1.12, 0.61, 1.20 | 0.88 | 0.29 |
| Kinetic layer, 50-frame bursts, 20,000 steps | 1.49, 1.21, 1.29, 1.32, 1.61 | 1.38 | 0.32 |
| Kinetic layer, 50-frame bursts, early-stopped | 1.53, 1.40, 1.23, 0.77, 1.30 | 1.24 | 0.30 |

| Plain flow, steps trained | 5k | 10k | 20k | 40k | 60k |
|---|---|---|---|---|---|
| 10-frame bursts, mean of five seeds | 168 | 6.0 | 3.3 | 2.5 | 2.2 |
| 50-frame bursts, mean of five seeds | 3.7 | 2.0 | 1.8 | 1.4 | 1.5 |

- **Early stopping does not fix the kinetic layer.** It removes the average bias on 10-frame bursts and triples the spread between seeds. The held-out set holds only a few exits, so its log-loss is decided by the common transitions and the chosen checkpoint's exit probability is close to arbitrary (0.0036 to 0.0077 at 10 ps against 0.0046 for MD).
- **The plain flow is under-trained, not overfitted.** Its error falls steadily with training and its held-out loss is still falling at 60,000 steps (0.947 to 0.928 on 10-frame bursts). The rare transition is the last thing it learns, and the loss does not show how far along it is.

**Exp 17c: counted kinetic layer** (`exp17c_ala2.py`). The flow conditioned on the destination state is kept. The state is drawn from a transition matrix counted on the torsion grid (pairs 10 frames apart inside the bursts, raised to the power lag / 10, summed over the cells of each coarse state), and frames are redrawn until they are in that state.

| Method | Seeds 0 to 4 | Mean | Mean abs. log error |
|---|---|---|---|
| Counted layer, 10-frame bursts, read at 50 ps (5 steps) | 1.02, 0.97, 1.06, 0.91, 1.10 | 1.01 | 0.06 |
| the same, read at 500 ps (50 steps) | 1.06, 0.97, 1.03, 0.99, 1.07 | 1.02 | 0.04 |
| Counted layer, 50-frame bursts, read at 50 ps (1 step) | 0.95, 1.10, 1.11, 0.93, 1.06 | 1.03 | 0.07 |
| the same, read at 500 ps (10 steps) | 1.04, 1.00, 1.11, 1.00, 1.12 | 1.06 | 0.05 |

- **With a counted layer the emulator has classical accuracy and produces full structures.** It follows the classical model seed by seed and does not drift over 50 chained steps. Bond-length spread 1.00.
- The second timescale at 50 ps is 1.0 to 1.1, except on two seeds of the 10-frame setting (2.1 and 3.4). Not diagnosed; starts in grid cells the training bursts never left from are told to stay in their state, which is the first thing to check.
- This is not an independent success. The layer counts on the same torsion grid the classical model and the read-out use, and on this molecule those two torsions are known to be the right coordinates. The test shows that the generator does not spoil a correct kinetic model, not that a kinetic model can be found.

**Conclusions**

- **A plain flow emulator gets the rare transition wrong on a real molecule**, by 1.5 to 2 times with multi-lag training and by 16 to 80 times as a one-step model. The direction is opposite to the toy (too slow here, too fast in Exp 16). The robust statement is that the rate of a rare transition is the least reliable thing a generative emulator learns, and its loss does not flag it.
- **The factorised design moves all of that error into the kinetic layer.** The generator follows the layer exactly, so the slow timescale is the layer's. This is a result for alanine dipeptide with 36 torsion states; ProtWorld reports that its generator reaches a requested rare state in 47% of attempts on tetrapeptides and 4% on protein domains.
- **A learned layer is not good enough with this much data** (1.15 to 1.41 with about 70 exits), and held-out log-loss does not select a better one.
- **A counted layer is as accurate as the classical model** (1.01 to 1.06). On this molecule that makes the emulator "classical Markov model plus conditional generator", which is the pattern of Deep Generative MSMs and MarS-FM; novelty would have to come from how the states and the layer are obtained when no good grid exists.
- Not tested here: larger molecules, where a grid cannot be built; explicit solvent; whether a published emulator shows the same bias (`cluster/README.md`; published numbers from other groups are collected in `HANDOFF.md`).

## Exp 18: are rates predictable across peptides? (tetrapeptides, pooled prior against per-peptide counts)

First test on public peptide MD, and the first with no emulator in it. Everything is in `pep4/`. It asks the question the surviving method idea rests on: if a kinetic layer has few observed transitions for a system, can transitions observed in other systems stand in for them?

**Data.** The MDGen tetrapeptide set (explicit solvent, 350 K, 100 ns per peptide): 400 randomly chosen training peptides (seed 0) and the 100 test peptides of the MDGen split. `fetch_torsions.py` downloads each trajectory, keeps the torsion angles every 1 ps and deletes the trajectory (1.3 GB in total; not in git).

**Units, states, events.** A unit is one torsion of one residue. Its states are basins of that torsion separated by at least 2 kT, found once per (residue type, torsion) in the pooled training histogram, so they are the same for every peptide. An event is a transition between two states of a unit on the chain sampled every 50 ps. Phi has two states for every residue except glycine and proline (main basin and left-handed region), chi1 three rotamers; psi has two states for a few residue types only.

**Design, fixed on the training peptides before the test peptides were read** (`exp18_explore.py`; rehearsal with every fifth training peptide held out, `exp18_pooling.py --dev`):

- Lag 50 ps: phi units read the same from 5 ps on; chi1 reads 0.98 of its lag-100 value; psi and chi2 are not Markovian as single torsions (0.85 to 0.88) and are secondary; by the same measure chi3 reads 0.91 and chi4 0.77, and their median relaxation times at a 50 ps lag (53 and 30 ps) are at or below the lag.
- Two priors per cell (residue type, torsion, from-state, to-state), fitted on training peptides only: the pooled rate of the cell ("type"), and a ridge Poisson regression on position and neighbour class ("context"; coding and penalty chosen by cross-validation inside the training set).
- Events of one trajectory are clustered: the two halves of a trajectory differ more than Poisson counts would, by a factor c = 1.4 (chi1), 1.7 (chi2), 2.0 (phi), 5.2 (psi), 1.0 (chi3, chi4). Counts are divided by c where they are combined with a prior.
- Prior strength a: rates of the units of a cell are Gamma-distributed around the prior with shape a, fitted on out-of-fold training predictions. a is the number of independent events the prior is worth.
- Test: rates from the first T ns of a test peptide by counts with the Jeffreys prior ("counts"), from the prior alone, and by the posterior mean ("shrunk"); all scored on the second 50 ns, which none of them sees. The test was run once.

**How many events 100 ns holds** (test peptides, `exp18_describe.py`)

| Torsion | Units | Transitions per unit, median | None | 1 to 4 | 5 to 19 | 20 or more |
|---|---|---|---|---|---|---|
| phi | 275 | 2 | 0.38 | 0.45 | 0.17 | 0.00 |
| psi | 55 | 18 | 0.09 | 0.16 | 0.27 | 0.47 |
| chi1 | 347 | 210 | 0 | 0 | 0 | 1.00 |
| chi2 | 184 | 332 | 0 | 0 | 0.01 | 0.99 |

- For 59 of the 100 test peptides the slowest unit is a phi flip (median relaxation time 7.6 ns, quartiles 3.0 to 12.7 ns), with a median of 2 transitions behind it. Over all 100 peptides the slowest unit rests on a median of 4 transitions; 65% rest on fewer than 10.
- So the reference MD of this test set does not determine the slowest backbone rate of a peptide. No phi unit has the 20 transitions in the second half that the timescale comparison below requires. (The slowest unit is picked from the peptide's own counts, which favours units with few events.)

**Prior strength** (events the prior is worth; fitted on the 400 training peptides, and re-estimated on the test peptides as a check)

| Torsion | Median events per transition in 100 ns | Type prior | Context prior | Context prior, on test |
|---|---|---|---|---|
| phi | 1 | 2.6 | 5.5 | 6.0 |
| psi | 9 | 1.3 | 5.4 | 1.9 |
| chi1 | 18 | 4.1 | 38 | 68 |
| chi2 | 60 | 7.4 | 68 | 22 |
| chi3 | 124 | 59 | 556 | 430 |
| chi4 | | 371 | 568 | 91 |

Re-estimated on the test peptides the type prior is worth 5.6 (chi2) and 76 (chi4) events, so the gain from context there is 4 times for chi2 and none to speak of for chi4. The median-events column is from the training peptides.

Calibration on the test peptides (observed events / predicted, whole test set): 0.98 to 1.03 for the type prior on phi and all chi; for the context prior 0.99 to 1.01 on chi and 0.87 on phi. Within phi the context prior is over-spread: the quarter of transitions it predicts rarest fire 2.4 times more often than predicted, the quarter it predicts most frequent 0.61 times.

**Slowest relaxation time of a unit**, median absolute log error against the second half (units whose second half has every state visited and at least 20 transitions). The prior columns use no MD of the test peptide.

| Torsion (units) | Counts, 2 ns | 5 ns | 10 ns | 20 ns | 50 ns | Type prior | Context prior | Shrunk to context, 50 ns |
|---|---|---|---|---|---|---|---|---|
| chi1 (338) | 1.01 | 0.62 | 0.41 | 0.28 | 0.21 | 0.33 | 0.18 | 0.18 |
| chi2 (175) | 0.67 | 0.48 | 0.34 | 0.21 | 0.19 | 0.23 | 0.15 | 0.14 |
| chi3 (57) | 0.45 | 0.32 | 0.21 | 0.16 | 0.14 | 0.11 | 0.10 | 0.10 |
| phi (0 of 275) | no reference | | | | | | | |

At 2 ns per-peptide counts give a value for only 86% (chi1) and about three quarters (chi2, chi3) of these units; the priors always do. The prior columns are over all units with a reference (correction, audit of 29 Dec 2026: they were first given as ranges, which came from scoring the priors only on the units where the counts at each length gave a value).

**Held-out counts of phi transitions** (mean Poisson deviance of the second-half counts; lower is better; transitions whose start state was visited in both windows)

| First T ns used | Counts | Type prior | Context prior | Shrunk to context |
|---|---|---|---|---|
| 5 | 8.77 | 1.39 | 1.28 | 1.26 |
| 10 | 5.15 | 1.44 | 1.29 | 1.28 |
| 20 | 3.20 | 1.63 | 1.46 | 1.44 |
| 50 | 2.35 | 1.80 | 1.51 | 1.44 |

**Findings**

- **Side-chain rates are predictable across peptides.** From other peptides alone, the context prior gives a chi1 unit's slowest relaxation time with a median error of 0.18, where 50 ns of the peptide's own MD gives 0.21 and 10 ns gives 0.41. The reference is itself 50 ns, so 0.18 is at its noise and the prior's own error is not resolved. On the rehearsal with held-out training peptides the two tied on chi1 (0.20 against 0.20), so "matches or beats 50 ns" is the supported wording. The same holds for chi2 and chi3.
- **Context is most of it.** Position and neighbour class make the prior about nine times stronger than residue type alone for chi1, chi2 and chi3 when fitted on the training peptides (4 to 38, 7 to 68, 59 to 556 events). Re-estimated on the test peptides the factor is 15 (chi1), 4 (chi2), 7.5 (chi3) and 1.2 (chi4). Coding the neighbour as one of 20 residues was not better than 8 classes with 400 peptides, except for psi, where it was chosen.
- **Backbone flips are weakly predictable, and nothing else is available for them.** The prior is worth about 5 to 6 independent events per transition, where 100 ns of the peptide's own MD holds a median of 1 (clustered) event. It predicts held-out phi counts better than per-peptide counts at every budget up to 50 ns (deviance 1.51 against 2.35). Its ranking within phi is poor (over-spread), so most of that comes from the pooled level, not from telling peptides apart.
- **Shrinking counts toward the prior is never clearly worse than either alone** (the largest adverse case is psi at 50 ns, 0.32 against 0.24 on 14 units; no noise estimate exists for this comparison), and gains little here: where the prior is strong (chi) it already matches 50 ns, and where data are scarce (phi) there is almost nothing to shrink.
- **The go/no-go question is answered yes**, with a limit: pooling carries real information about rates of unseen peptides. For the process that is slowest in most of these peptides it is the only information there is, and this data set cannot say how good it is.

**Caveats**

- Units are single torsions and are treated as independent. Coupled motions and the slowest collective coordinate of a peptide (what a TICA read-out sees) were not analysed, so "slowest unit" is not yet "slowest implied timescale".
- The prior's error on the chi torsions is bounded below by the 50 ns reference; the phi prior has no reference at all. Longer MD of a few test peptides is needed to measure either.
- Residue type, position and neighbour class are a hand-made description of context. A learned next-state classifier of the kind ProtWorld uses sees the same information; whether counted and shrunk rates beat it on rare transitions is the comparison that matters for a method, and it was not run.
- Tetrapeptides have no tertiary structure. Local context may predict far less in a folded protein.
- One training-set draw (400 of 3109 peptides), one run of the test, no seeds to vary. The clustering factor and the Gamma model are simple choices; psi fits them badly (c = 5.2).

## Exp 19: counted priors against learned next-state classifiers, on unseen peptides

Same data, units, states and lag as Exp 18 (`pep4/exp19_classifier.py`). Exp 18 compared the pooled prior only with per-peptide counts. This compares it with a learned layer of the kind ProtWorld uses. No predictor sees any MD outcome of a test peptide.

- **Type prior, context prior**: the counted priors of Exp 18, unchanged.
- **Context classifier**: a 256 x 3 network on the context (residue, torsion, current state, position, both neighbours as residues), trained by cross-entropy. This is slightly more than the context prior gets, which codes the neighbours as 8 classes for every torsion except psi.
- **Structure classifier**: a 256 x 3 network on the peptide's sequence and current conformation (sine and cosine of all torsions, and their states), predicting the next state of every unit. It is evaluated along the test peptide's own MD frames: it sees each frame, not what follows.
- **Anchored structure classifier**: the same network, with each unit's transition probabilities rescaled so that their sum over the frames equals the context prior's expected count. The network decides when a transition happens, the counted prior how often.

Training: 360 of the 400 training peptides, 40 held out for early stopping (the counted priors use all 400 and cross-validate inside them). Width, dropout and weight decay of the structure classifier were tuned on the held-out training peptides (`exp19_runs/tune.txt`; without regularisation it overfits from step 4,000); chosen: dropout 0.3, weight decay 0.01, 10,000 steps. Five seeds; mean with lowest and highest seed in brackets. Classifiers are reported early-stopped; end-of-training values are in `exp19_runs/test.txt` (nearly the same for the structure classifier, up to 20% different in deviance for the context classifier). The test was run once.

**Rates on the 100 test peptides**: events observed / events predicted over 100 ns, and mean Poisson deviance of the counts per unit-transition (lower is better)

| Torsion (events) | Context prior | Context classifier | Structure classifier |
|---|---|---|---|
| chi1 (74,188) | 0.99 / 1.96 | 0.99 / 2.38 (2.28 to 2.45) | 1.11 (1.09 to 1.13) / 3.53 (3.36 to 3.69) |
| chi2 (64,390) | 1.01 / 5.01 | 1.01 / 5.45 (5.30 to 5.63) | 1.01 (1.01 to 1.03) / 6.91 (6.75 to 7.16) |
| chi3 (37,684) | 1.00 / 1.35 | 1.01 / 1.85 (1.76 to 2.04) | 0.95 (0.94 to 0.97) / 3.96 (3.67 to 4.49) |
| chi4 (17,992) | 0.99 / 2.76 | 0.98 / 3.01 (2.84 to 3.11) | 0.93 (0.92 to 0.94) / 4.09 (3.79 to 4.35) |
| phi (727) | 0.87 / 2.14 | 0.98 (0.96 to 1.02) / 2.11 (2.02 to 2.32) | 1.62 (1.53 to 1.79) / 2.51 (2.43 to 2.64) |
| psi (1,928) | 0.97 / 15.2 | 0.95 (0.86 to 1.00) / 10.3 (9.6 to 11.4) | 1.20 (1.11 to 1.33) / 9.3 (8.8 to 9.9) |

**Cross-entropy per 50 ps step on the test peptides** (the quantity the classifiers are trained on; lower is better)

| Torsion | Type prior | Context prior | Context classifier | Structure classifier | Anchored structure classifier |
|---|---|---|---|---|---|
| chi1 | 0.373 | 0.362 | 0.363 | 0.358 | 0.355 |
| chi2 | 0.477 | 0.467 | 0.468 | 0.449 | 0.447 |
| chi3 | 0.772 | 0.769 | 0.770 | 0.765 | 0.759 |
| chi4 | 0.895 | 0.894 | 0.894 | 0.887 | 0.882 |
| phi | 0.00881 | 0.00850 | 0.00848 | 0.00861 | 0.00849 |
| psi | 0.0829 | 0.0799 | 0.0775 | 0.0665 | 0.0700 |

Seed ranges of the cross-entropies are at most 0.003 (structure classifier on chi4), otherwise 0.002 or less, and 0.0001 on phi. The anchored classifier is below the plain one on all four chi with seed ranges that do not overlap.

**Slowest relaxation time of a unit**, median absolute log error against the second 50 ns (the structure classifier's rates are its mean prediction over the first 50 ns of frames). For scale, 50 ns of the peptide's own MD gives 0.21 (chi1), 0.19 (chi2), 0.14 (chi3) in Exp 18.

| Torsion (units) | Context prior | Context classifier | Structure classifier | Anchored structure classifier |
|---|---|---|---|---|
| chi1 (338) | 0.176 | 0.179 (0.167 to 0.189) | 0.221 (0.192 to 0.235) | 0.186 (0.183 to 0.190) |
| chi2 (175) | 0.148 | 0.149 (0.143 to 0.154) | 0.165 (0.155 to 0.172) | 0.165 (0.163 to 0.167) |
| chi3 (57) | 0.103 | 0.113 (0.106 to 0.121) | 0.130 (0.118 to 0.147) | 0.100 (0.097 to 0.102) |
| chi4 (20) | 0.111 | 0.103 (0.093 to 0.115) | 0.252 (0.215 to 0.265) | 0.117 (0.111 to 0.123) |
| psi (14) | 0.478 | 0.389 (0.274 to 0.588) | 0.308 (0.271 to 0.372) | 0.452 (0.446 to 0.466) |

**Findings**

- **Given the same information, counting and learning are about equal.** The context classifier and the context prior agree on totals and on relaxation times. The counted prior has the lower deviance on the side chains (1.96 against 2.38 on chi1, 1.35 against 1.85 on chi3); the classifier is slightly better on phi and clearly better on psi. So the case for a counted layer is not that counting beats a network.
- **On the side chains the structure classifier has the best cross-entropy and the worst rates.** Seeing the conformation lowers its cross-entropy on every side-chain torsion and on psi. (Narrowed after the audit of 29 Dec 2026. On psi it also has the best deviance and relaxation error, so "worst rates" does not hold there. On chi2 its totals are right. On phi, where its totals are furthest off, its cross-entropy is also worse than the context models', 0.00861 against 0.00850 and 0.00848, so there the loss does show it.) On the same test peptides its expected number of events is off by 5 to 11% on chi1, chi3 and chi4 and by a factor of 1.6 on backbone flips (too few), its deviance is 1.4 to 2.9 times the context prior's on the side chains, and its relaxation-time error is higher on every chi (0.22 against 0.18 on chi1, 0.25 against 0.11 on chi4). On the one-seed rehearsal with held-out training peptides the network without dropout over-predicted flips instead (0.70) and had side-chain totals within 2%, so the sign and size of the error depend on the regularisation: this is a result for one small network chosen by 0.0003 nats of held-out cross-entropy. This is the earlier finding (Exp 7, 17) on real, unseen peptides: the training loss does not show the rate error.
- **Anchoring gives the best cross-entropy on all four side-chain torsions** (0.355, 0.447, 0.759, 0.882), better than the classifier and the prior it is built from, with the prior's rates by construction. On phi it equals the prior. On psi it is worse than the plain classifier (0.0700 against 0.0665), because the counted prior is poor there: psi as a single torsion is not a good unit.
- On backbone flips there is no reference time, but the event totals do separate the predictors: with 727 events and a clustering factor of about 2 the sampling error of the total is about 5%, so the structure classifier's 1.62 is far outside it and the context prior's 0.87 is a real, mild over-prediction. (An earlier version said nothing separates the predictors there.)

**What this suggests for the method.** Split the kinetic layer in two: how often a transition happens (a pooled, context-level rate model that can be counted, calibrated, shrunk toward the system's own counts and given an uncertainty) and when it happens (a structure-conditional network). The network is then constrained to reproduce the rate model's expected counts. Here that was done after training, by rescaling; doing it inside training is untested. Close relatives are the multiplicative constraint layer of climate downscaling (Harder et al., arXiv 2208.05424), ACE2's moisture corrector, and the multiplicative adjustment of a classifier to a known class distribution (Kull & Flach 2015; Heiser et al., arXiv 2111.02529). Those rescale all classes and renormalise; here the off-diagonal probabilities are rescaled and the diagonal takes the remainder. The closest work in MD constrains one LSTM's mean number of transitions on one system (Tsai et al., arXiv 2203.00597). The combination in a transferable emulator was not found; see `HANDOFF.md`, "Novelty check of the anchored layer".

**Caveats**

- 400 of the 3109 training peptides. A classifier trained on all of them may calibrate better; so would the counted prior.
- The structure classifier is a small network on torsions, not ProtWorld's model, and it is evaluated along MD frames. No generator and no rollout is involved, so nothing here is yet a statement about an emulator's timescales.
- Anchoring uses the number of frames a test trajectory spends in each state. In a rollout that number is not known in advance; the constraint would have to hold in expectation.
- Only units with at least 20 transitions in the second half have a reference time, so backbone flips are judged on counts alone.
- The "events the predictor is worth" measure of Exp 18 was computed too (`exp19_runs/test.json`) but is unstable when the totals are off, and is not used here.
- The anchored column of the relaxation-time table carries no independent information: with the rates rescaled to the context prior's, its relaxation times are the prior's by construction. The small differences in the table come from rescaling over all 100 ns of frames while averaging the rates over the first 50 ns (audit of 29 Dec 2026). The anchored classifier's own evidence is the cross-entropy table.
- The rehearsal (`--dev`) of this experiment and of Exp 20 is not a clean hold-out: its 40 peptides are also the early-stopping set of the classifiers and the set the classifier's regularisation was tuned on, and the states and the prior settings come from all 400 training peptides. Rehearsal numbers for the classifiers are therefore optimistic. The test peptides are not touched by any of this.
- The same 100 test peptides are scored in Exp 18, 19 and 20, each designed after the previous one's test tables had been read, and again in Exp 23 and 24. They are no longer a fresh test set for the project as a whole.

## Exp 20: the layers of Exp 19 in closed loop (rollouts), on unseen peptides

Exp 19 scored the layers along MD frames. Here each layer drives a trajectory (`pep4/exp20_rollout.py`). At every 50 ps step the layer picks the next state of every unit from the current frame, a generator draws the next frame given the states, and the layer then sees only that generated frame. Every rollout starts at the first MD frame of the test peptide and runs 100 ns, like the MD it is compared with; 16 replicas per peptide.

**This section was rewritten on 29 Dec 2026 after an audit; the tables are from a rerun with corrected read-outs. What changed is listed at the end of the section.**

- **Layers.** Context prior (every unit an independent Markov chain); structure classifier (Exp 19, five seeds); anchored classifier.
- **Anchoring without MD of the peptide.** For every unit and transition, the classifier's probabilities are multiplied by a factor chosen so that their mean over the frames the rollout itself generates equals the context prior's rate. The factors are set in a 50 ns calibration rollout and then frozen.
- **Generator.** Each residue's torsions are drawn together from training-peptide frames of the same residue type and chain position in the same states ("pooled": nothing from the test peptide). A second generator draws from the test peptide's own MD frames instead ("own"). The tables show the pooled one; both are in `exp20_runs/test.txt`.
- **Long-lag target, added after the rehearsal.** A unit's target rates are the context prior's 50 ps rates times one factor, chosen so that the unit's slowest relaxation time equals that of the same pooled model fitted to transitions at a lag of 500 ps. The factor is clipped to 0.1 to 2.0. Units the 500 ps model puts below 167 ps, or for which it is not a valid transition matrix, are left unchanged; that is most chi3 and chi4 units. Median factor: 0.82 (phi), 0.56 (psi), 0.90 (chi1), 0.68 (chi2), 1.00 (chi3, chi4).
- **"Same model" row.** One replica of the context-prior rollout plays the MD and the other fifteen the rollout. This is what every read-out gives when the model is exactly right, at these lengths.
- **Protocol.** Rehearsed on 40 held-out training peptides (`exp20_runs/dev.txt`), where the long-lag target was added; then the test. Mean over five classifier seeds, lowest and highest in brackets.

**Transitions in 100 ns, MD / rollout** (1.0 is right; above 1 means the rollout has too few)

| Torsion (transitions in MD) | Same model | Context prior | Structure classifier | Anchored classifier |
|---|---|---|---|---|
| phi (727) | 0.99 | 0.95 | 2.09 (1.84 to 2.52) | 0.97 (0.95 to 0.98) |
| psi (1,928) | 1.01 | 1.08 | 1.51 (1.29 to 1.76) | 1.08 (1.02 to 1.11) |
| chi1 (74,188) | 1.00 | 0.99 | 1.08 (1.06 to 1.09) | 1.00 |
| chi2 (64,390) | 1.00 | 1.01 | 0.94 (0.93 to 0.96) | 1.01 |
| chi3 (37,684) | 0.99 | 1.00 | 0.93 (0.92 to 0.94) | 1.00 |
| chi4 (17,992) | 1.01 | 1.00 | 0.93 (0.92 to 0.96) | 1.00 |

The two halves of the MD agree on every torsion (second / first: 1.00 for phi, 0.98 to 1.03 elsewhere). With 727 flips and a clustering factor of about 2, the sampling error of the phi total is about 5%.

**Slowest relaxation time of a unit at a lag of 500 ps, rollout / MD, median over units.** Read in pieces of 50 ns on both sides and compared with the second 50 ns of MD. Only units whose relaxation time at 50 ps is at least 250 ps enter; no chi3 or chi4 unit qualifies, so those torsions cannot be judged at this lag.

| Torsion (units) | MD, first / second 50 ns | Same model | Context prior | Structure classifier | Anchored | Context prior, long lag | Anchored, long lag |
|---|---|---|---|---|---|---|---|
| psi (11) | 0.88 | 1.08 | 0.65 | 0.67 (0.58 to 0.74) | 0.76 (0.68 to 0.83) | 1.20 | 1.36 (1.11 to 1.55) |
| chi1 (264) | 1.06 | 1.00 | 0.92 | 0.99 (0.95 to 1.03) | 0.94 (0.93 to 0.95) | 0.99 | 1.03 (1.02 to 1.04) |
| chi2 (49) | 0.90 | 1.04 | 0.76 | 0.79 (0.77 to 0.83) | 0.83 (0.80 to 0.85) | 0.96 | 1.05 (1.02 to 1.07) |

At a lag of 50 ps the anchored classifier is at 1.00 to 1.03 on chi1 to chi4 and the plain classifier at 1.10, 0.89, 0.89, 0.72.

**What the long-lag target costs at 50 ps** (transitions, MD / rollout)

| Torsion | Counted at 50 ps: context prior | with long-lag target | Counted at 500 ps: context prior | with long-lag target |
|---|---|---|---|---|
| phi | 0.95 | 1.09 | 0.81 | 0.94 |
| psi | 1.08 | 1.97 | 0.60 | 0.95 |
| chi1 | 0.99 | 1.12 | 0.93 | 0.97 |
| chi2 | 1.01 | 1.36 | 0.93 | 1.01 |
| chi3 | 1.00 | 1.15 | 0.96 | 0.99 |
| chi4 | 1.00 | 1.11 | 0.99 | 1.00 |

The deviance of the 50 ps counts rises with it: 6.6 to 21 on chi2, 1.3 to 13 on chi3, 1.5 to 21 on chi4.

**Slowest timescale of the peptide, rollout / MD.** Read-out of `cluster/kinetics_ratio.py` on torsion features: states fitted on the first 50 ns of MD, the second 50 ns scored, equal lengths (8 of the 16 replicas), lag 200 ps. 67 of 100 test peptides have a resolved timescale (median 1.6 ns).

| Layer | Median ratio | Median absolute log error | Quartiles of the ratio |
|---|---|---|---|
| Same model (69 peptides) | 1.13 | 0.32 | 0.79 to 1.50 |
| Context prior | 0.54 | 0.66 | 0.39 to 0.86 |
| Structure classifier | 0.58 (0.58 to 0.60) | 0.59 | 0.37 to 0.78 |
| Anchored classifier | 0.59 (0.56 to 0.63) | 0.60 | 0.39 to 0.98 |
| Context prior, long lag | 0.66 | 0.60 | 0.44 to 1.01 |
| Anchored classifier, long lag | 0.67 (0.63 to 0.74) | 0.55 | 0.46 to 1.12 |

Two quarters of the MD against each other give a ratio of 1.18 and an error of 0.47 on 66 peptides; that compares 25 ns pieces and is not the floor of the rows above. The same-model row is.

**The same on 100 fresh peptides.** The test peptides above had been scored by Exp 18 and 19 before. The 100 peptides of the MDGen validation split had not been used by anything here. Exp 20, 22 and 23 were scored on them in one batch on 29 Dec 2026, each once and after all three had been rehearsed on held-out training peptides, so none of the three designs followed a validation table (`exp20_runs/val.txt`). Anything designed after that batch is not fresh to them.

| | Same model | Context prior | Structure classifier | Anchored classifier | Context prior, long lag | Anchored, long lag |
|---|---|---|---|---|---|---|
| phi transitions, MD / rollout (814) | 1.00 | 1.06 | 2.28 (2.02 to 2.77) | 1.08 (1.07 to 1.08) | 1.15 | 1.15 |
| psi transitions (1,724) | 0.97 | 0.98 | 1.54 (1.39 to 1.74) | 0.98 (0.96 to 1.01) | 1.66 | 1.63 |
| chi1 transitions (71,982) | 1.00 | 0.99 | 1.09 (1.07 to 1.11) | 1.00 | 1.12 | 1.13 |
| chi2 transitions (64,861) | 1.00 | 1.01 | 0.96 (0.95 to 0.97) | 1.01 | 1.34 | 1.34 |
| chi3 transitions (38,672) | 1.00 | 1.00 | 0.94 (0.92 to 0.95) | 1.00 | 1.14 | 1.14 |
| chi4 transitions (13,530) | 0.99 | 1.00 | 0.94 (0.92 to 0.96) | 1.00 | 1.00 | 1.00 |
| psi time at 500 ps, rollout / MD (13 units) | 1.10 | 0.56 | 1.07 (0.94 to 1.26) | 0.76 (0.68 to 0.89) | 0.96 | 1.10 |
| chi1 time at 500 ps (277 units) | 0.95 | 0.86 | 0.97 (0.91 to 1.00) | 0.87 | 0.96 | 0.97 |
| chi2 time at 500 ps (46 units) | 0.90 | 0.69 | 0.72 (0.67 to 0.74) | 0.73 (0.70 to 0.74) | 0.89 | 0.96 |
| Peptide timescale, rollout / MD (78 peptides) | 0.98 | 0.63 | 0.64 (0.62 to 0.67) | 0.68 (0.66 to 0.70) | 0.76 | 0.79 (0.77 to 0.83) |
| Its median absolute log error | 0.28 | 0.54 | 0.53 | 0.51 | 0.46 | 0.43 |

The findings below hold on these peptides too: the classifier has less than half of MD's backbone flips and is 4 to 9% off on the side chains, anchoring brings every total to within 2% (8% on flips), the 50 ps layers are too fast on chi2 and at the peptide level, and the long-lag target trades 50 ps transitions for 500 ps ones. In this set the second half of the MD has 18% fewer flips than the first, about two sampling errors.

**Findings**

- **Anchoring holds in closed loop, with no MD of the peptide.** Left alone, the structure classifier produces half the backbone flips MD shows (2.09) and is off by 6 to 8% on every side-chain torsion. Calibrated on its own generated frames toward the pooled rates, it is within 1% on the side chains and at 0.97 on flips, which is inside the sampling error; on psi it is at 1.08, the prior's own error there. Its unit relaxation times at 50 ps then match the counted prior's (median error 0.17, 0.15, 0.10, 0.12 on chi1 to chi4, against 0.22, 0.19, 0.14, 0.33 for the plain classifier; a correct model reads 0.14, 0.09, 0.06, 0.09). The side-chain part of this restates Exp 18: the context prior was already known to be calibrated to 1% on these peptides, and anchoring hands the classifier that calibration. On chi2 the sign of the classifier's error differs from Exp 19 (too many transitions in rollout, about right along MD frames).
- **A rollout that reproduces the 50 ps rates is too fast on psi and chi2, and at the peptide level.** Unit relaxation times at 500 ps are 0.65 to 0.76 of MD on psi and 0.76 to 0.83 on chi2, where a correct model reads 1.01 to 1.03 (lowest of eight draws 0.88 to 0.91). Chi1 is close (0.92 to 0.99 against 0.98). The peptide timescale is 0.54 to 0.59 of MD where a correct model reads 1.09 (1.01 to 1.13), with an error about twice the correct-model one. Too fast is what ProtWorld reports for its tetrapeptide rollouts; across published emulators the direction is mixed (HANDOFF, literature check). Exp 21 looks at where the missing memory is.
- **The classifier may carry a little of the memory.** At 500 ps the anchored classifier is above the context prior on chi2 (0.83 against 0.76) and psi (0.76 against 0.65). The psi difference rests on 11 units.
- **A long-lag target trades the 50 ps rates for the 500 ps ones.** It brings the 500 ps unit times to 0.96 to 1.05 on chi1 and chi2 and the transition counts at a 500 ps lag to within 6%. In exchange MD has 11 to 36% more transitions at 50 ps than the rollout on the side chains and twice as many on psi, where the target also overshoots the time (1.20 to 1.36). The peptide timescale moves from 0.54 to 0.59 up to 0.66 to 0.67: still a third too fast. A single rate per transition cannot match both lags.
- **Two memoryless generators gave similar results.** Frames from training peptides and frames from the peptide's own MD gave peptide ratios within 0.06 of each other, and 84% of the ratio entries within 0.02 (71% when the deviance and error columns are counted too; audit). For the context-prior rows this is true by construction at the unit level, since that layer ignores the frame. Unseen state combinations: 0.03 to 0.07% of residue draws with the pooled generator, 0.6 to 2.4% with the peptide's own.

**What this adds to the method.** One-step rates at 50 ps are not enough: either the layer needs memory (Exp 22), or the generator must carry it in the frame, or the step must be longer. A constraint on what the rollout shows at a long lag, instead of the one-step rate, is untested; the one tried here was one scalar per unit and pays at 50 ps.

**Caveats**

- Both generators are memoryless: the next frame depends on the states only, not on the previous frame. Whatever slow motion MD has inside a state is lost, and the peptide read-out on continuous torsion features sees that. So the gap at the peptide level cannot be assigned to the layer. From the audit: for 19 of the 67 resolved peptides the slowest MD coordinate follows a psi torsion that has a single state here, which no layer can move; leaving those out moves the context prior's ratio from 0.54 to 0.57.
- "Resolved" selects peptides whose MD timescale is 0.6 to 5 ns. 27 of the 33 others are left out for being slower than 5 ns; over all 100 peptides the context prior's median ratio is 0.44. With 10 or 50 states, or a lag of 100 or 400 ps, it stays between 0.50 and 0.55; with the two MD halves swapped it is 0.63 (audit).
- The long-lag target was designed after seeing the rehearsal, and the rehearsal peptides are not a clean hold-out (Exp 19, caveats). These test peptides had already been scored in Exp 18 and 19.
- Backbone flips have no reference time, as before, and the long-lag factor for phi is mostly estimation noise (audit).
- The same-model entries of the relaxation-time columns and of the peptide row are on slightly different sets from the rows next to them, because a unit or peptide counts when its reference is resolved and the reference differs: 22, 278 and 56 units against the 11, 264 and 49 in the row labels on the test peptides; 16, 282 and 50 against 13, 277 and 46 on the fresh ones; 79 peptides against 78.

**The "same model" row is one draw; what a correct model reads is a distribution (second audit, 1 Jan 2027).** The row lets replica 0 of a rollout play the MD. Letting each of the eight kept replicas play it in turn gives the spread, and shows that replica 0 on the fresh peptides was the lowest of the eight. The rollout code now prints this on every run (`same model, draws` in the result files; the numbers below are from `exp25_runs/`, which share the context-prior rollout with Exp 20, 22 and 23).

| What a correct model reads, mean over eight draws (lowest to highest) | Rehearsal (40 peptides) | Fresh (validation) | Test |
|---|---|---|---|
| Peptide timescale, rollout / MD | 1.08 (0.92 to 1.22) | 1.11 (0.98 to 1.17) | 1.09 (1.01 to 1.13) |
| Its error | 0.28 (0.18 to 0.41) | 0.28 (0.24 to 0.34) | 0.29 (0.25 to 0.37) |
| chi1 time at 500 ps | 0.99 (0.94 to 1.01) | 0.98 (0.94 to 1.00) | 0.98 (0.95 to 1.01) |
| chi2 time at 500 ps | 1.02 (0.92 to 1.11) | 0.99 (0.88 to 1.07) | 1.01 (0.91 to 1.08) |
| psi time at 500 ps | 1.09 (0.85 to 1.26) | 1.00 (0.83 to 1.11) | 1.03 (0.88 to 1.17) |

So a correct model reads about 1.1 at the peptide level on every set, not the 0.98 the single draw gave on the fresh peptides, and a median over peptides moves by up to 0.1 from draw to draw. The "same model" rows in the tables of Exp 20, 22, 23 and 25 are that single draw and are left as they were run; the statements in the text now use the eight-draw values. Against them the memoryless layers read 0.50 to 0.57 of a correct model on both sets, which agree better across the two sets than the single draws suggested (0.48 and 0.64).

**What the audit changed (29 Dec 2026).** The first version of this section is in the git history (commit `3de8c2f`).

- The 500 ps unit times compared rollouts pooled over 16 x 100 ns with 50 ns of MD. Near the resolution of the lag a shorter trajectory reads longer, so a correct model read 0.7 to 0.8 on chi3 and chi4. The first version reported "0.7 to 0.85 of MD on chi2 and chi3" and a chi3 and chi4 row; the chi3 and chi4 entries were artefact and chi2 was overstated (0.71 then, 0.76 now).
- "A long-lag target corrects the units" became a trade, once the same-model row and the 50 ps cost were added.
- The phi "noise level of 0.73" was produced by a pseudo-count in the total. The halves agree to 1.00.
- "Error not far above the MD noise level" used the two-quarters figure as the floor. Against the same-model floor the error is about twice as large.
- The statement that re-crossings of state boundaries cause the memory was made without a test (see Exp 21).

## Exp 21: where the memory at a 50 ps step comes from (MD only, training peptides)

Exp 20 found that rollouts which reproduce the 50 ps rates relax too fast, and its first write-up put that down to re-crossings of state boundaries without testing it. This is the test (`pep4/exp21_memory.py`, output in `pep4/exp21_runs/train.txt`). It also replaces the planned repeat of Exp 18 to 20 with core-set states.

One measurement for every row: fit a 50 ps Markov model on a 50 ns half of a trajectory, simulate it for 50 ns eight times, read the unit's slowest relaxation time at a 500 ps lag from each simulated chain with the estimator used for MD, and divide by the time read from the MD half. 1.0 means the 50 ps model reproduces the unit's 500 ps relaxation. 150 training peptides; units with a relaxation time of at least 250 ps at a 50 ps lag and at least 50 transitions (16 psi, the first 150 qualifying chi1 and 62 chi2 units, two halves each; no chi3, chi4 or phi unit qualifies).

| 50 ps Markov model on | psi | chi1 | chi2 | States of the model (median) |
|---|---|---|---|---|
| The unit alone, basin states (Exp 18 to 20) | 0.47 | 0.90 | 0.73 | 2 to 3 |
| The unit alone, core-set states, cores of 2 kT | 0.53 | 0.88 | 0.82 | 2 to 3 |
| The unit alone, cores of 1 kT | 0.61 | 0.90 | 0.79 | 2 to 3 |
| The unit alone, cores of 0.5 kT | 0.63 | 0.87 | 0.83 | 2 to 3 |
| The unit and the states of its residue | 0.63 | 0.92 | 0.84 | 6 to 16 |
| The same with finer states (basins of 1 kT) | 0.60 | 0.93 | 0.86 | 8 to 16 |
| The unit and the states of the whole peptide | 0.85 | 0.99 | 0.97 | 154 to 242 |

Core-set states: a frame keeps the state of the last core its torsion visited, so an excursion over a boundary that returns is not a transition.

**Findings**

- **The memory is real for psi and chi2 and small for chi1.** A chain with the unit's own 50 ps rates relaxes at 0.47 (psi), 0.73 (chi2) and 0.90 (chi1) of the MD time at a 500 ps lag. Chi3, chi4 and phi cannot be judged at this lag.
- **Neither explanation accounts for it alone.** Core-set states recover between a tenth and a third of the gap on psi and between a fifth and a third on chi2, depending on the core width, and nothing on chi1. Conditioning on the rest of the residue recovers about as much (chi2 0.73 to 0.84, psi 0.47 to 0.63).
- **Controls (second audit, 1 Jan 2027).** Units that are Markov at 50 ps by construction read 0.97 to 1.01 on chi1 and chi2 and 0.92 to 0.97 on psi through this measurement, so the equal-length construction is sound and the psi value carries a bias of a few percent. A different random stream moves entries by up to 0.04. Conditioning on unrelated extra states of the same number gives 0.77 on chi2 and 0.52 on psi, against 0.84 to 0.88 and 0.61 to 0.63 for the real rest of the residue: the gain from the residue's other torsions is not an artefact of having more states.
- **The whole-peptide row is not evidence.** It reaches 0.85 on psi and 0.97 to 0.99 on chi1 and chi2, but a model with 150 to 240 states fitted from 1,000 frames partly memorises the trajectory.

**Correction (29 Dec 2026).** The first version of this section compared a model's exact prediction with a finite MD estimate and selected units on the noisy 500 ps time. Both inflate the effect; it reported 0.48, 0.90, 0.66 for the unit alone and concluded that "most of the memory is in the other torsions" (0.88 for chi2 with the residue). At equal lengths that conclusion does not hold: the residue recovers about a third.

**Caveats:** training peptides only, MD only; a few dozen psi values; the comparison of the residue rows with the core rows is within the spread one would expect between such rows (no interval was computed).

## Exp 22: a layer that sees its own history, on 100 fresh peptides

Exp 21 found memory at the 50 ps step on psi and chi2. Here the structure classifier is also given the states of every unit 1, 2, 4, 8 and 16 steps back and the time since each unit last changed state (`pep4/exp22_history.py`), as video and weather models are given several past frames. Same network size, training and anchoring as before; in a rollout the layer keeps its own history. Memoryless generator of Exp 20. Rehearsed on the 40 held-out training peptides, then scored once on the 100 validation peptides (`exp22_runs/val.txt`); three seeds.

**Cross-entropy along MD frames** (lower is better)

| Torsion | Structure classifier | With history |
|---|---|---|
| phi | 0.00966 | 0.00985 |
| psi | 0.0641 | 0.0632 |
| chi1 | 0.350 | 0.351 |
| chi2 | 0.467 | 0.468 |
| chi3 | 0.793 | 0.795 |
| chi4 | 0.875 | 0.875 |

**Rollouts: slowest relaxation time of a unit at a 500 ps lag, and the peptide timescale, rollout / MD**

| | Same model | Context prior | Anchored classifier | Anchored, with history |
|---|---|---|---|---|
| psi (13 units) | 1.10 | 0.56 | 0.70 (0.68 to 0.72) | 1.19 (1.02 to 1.36) |
| chi1 (277 units) | 0.95 | 0.86 | 0.87 | 0.94 (0.93 to 0.95) |
| chi2 (46 units) | 0.90 | 0.69 | 0.74 (0.73 to 0.74) | 0.86 (0.85 to 0.87) |
| chi2, median absolute log error | 0.25 | 0.48 | 0.38 | 0.22 |
| Peptide timescale (78 peptides) | 0.98 | 0.63 | 0.68 (0.66 to 0.70) | 0.73 (0.71 to 0.76) |
| Its median absolute log error | 0.28 | 0.54 | 0.51 | 0.45 (0.42 to 0.48) |

Without anchoring the history layer has the same wrong totals as the plain classifier (backbone flips 2.45 against 2.37, side chains 4 to 8% off) and a peptide ratio of 0.62; anchored, its totals are within 2% (8% on flips).

**Findings**

- **History does not lower the one-step loss**, except slightly on psi. Judged by cross-entropy the history is worthless.
- **In rollouts it restores half to two thirds of the unit-level memory.** With anchoring, the relaxation times at 500 ps move from 0.87 to 0.94 on chi1 and from 0.74 to 0.86 on chi2, where a correct model reads 0.98 (0.94 to 1.00 over eight draws) and 0.99 (0.88 to 1.07): about two thirds of the gap on chi1 and half on chi2. The gain itself is firm, since both rows share the reference. This is the second case here of a property of rollouts that the training loss does not show (after the event totals of Exp 19).
- **The peptide timescale is not shown to move** (0.68 to 0.73 on 78 peptides; a difference of 0.05 is not resolved there). Exp 23 changes the generator instead.
- Anchoring is needed for either layer: the history layer alone has the plain classifier's totals.

**Caveats:** psi rests on 13 units whose MD halves disagree (1.28); the history features were chosen once, not tuned; one network size.

## Exp 23: a generator that sees the previous frame (analog generator), on 100 fresh peptides

In Exp 20 the generator was memoryless: the next frame depended on the chosen states only. Exp 20 could therefore not say whether the gap at the peptide level belongs to the layer. Here the generator is given the previous frame (`pep4/exp23_analog.py`).

- **Analog generator.** The next torsions of a residue are copied from a stored pair (frame, frame 50 ps later) of a training-peptide residue of the same type and chain position: one of the 10 pairs whose first frame is nearest to the residue's current torsions. Nothing is trained. The name is from analog forecasting in meteorology.
- **With a layer.** The layer picks the next states as in Exp 20; the pair is taken among pairs that end in those states.
- **Without a layer ("free").** No states and no layer: the pair is taken among all pairs of that residue type and position. The states are read off the frame afterwards, for scoring only.
- **Peptides.** The 100 peptides of the MDGen validation split (`pep4/4AA_val.csv`), scored in the same batch as Exp 20 and 22, before any validation table had been read (see Exp 20). Rehearsed on the 40 held-out training peptides with 2, 10 and 50 neighbours (`exp23_runs/dev.txt`, `dev_k2_k50.txt`: the peptide ratios moved by at most 0.03 for the free generator); then scored once with 10 (`exp23_runs/val.txt`). Three classifier seeds, 16 replicas of 100 ns.

**Slowest timescale of the peptide, rollout / MD** (read-out of Exp 20; 78 of 100 peptides resolved)

| Layer | Generator | Median ratio | Median absolute log error | Quartiles of the ratio |
|---|---|---|---|---|
| Same model (79 peptides) | | 0.98 | 0.28 | 0.76 to 1.33 |
| Context prior | memoryless (Exp 20) | 0.63 | 0.54 | 0.47 to 0.93 |
| Context prior | analog | 0.80 | 0.39 | 0.57 to 1.10 |
| Structure classifier | analog | 0.81 (0.77 to 0.85) | 0.41 (0.34 to 0.49) | |
| Anchored classifier | analog | 0.87 (0.84 to 0.90) | 0.34 (0.33 to 0.36) | |
| None | free analog | 1.01 | 0.39 | 0.70 to 1.58 |

**The same on the 100 test peptides of Exp 18 to 20** (`exp23_runs/test.txt`; run afterwards, because MDGen is scored on these peptides. They had been used to design the layers, not this generator.)

| Layer | Generator | Median ratio | Median absolute log error |
|---|---|---|---|
| Same model (69 peptides) | | 1.13 | 0.32 |
| Context prior | memoryless | 0.54 | 0.66 |
| Context prior | analog | 0.74 | 0.45 |
| Structure classifier | analog | 0.77 (0.73 to 0.83) | 0.44 (0.38 to 0.48) |
| Anchored classifier | analog | 0.79 (0.75 to 0.84) | 0.45 (0.44 to 0.48) |
| None | free analog | 0.92 | 0.30 |

Unit relaxation times at 500 ps for the free generator on these peptides: 0.99 (chi1) and 0.94 (chi2), where a correct model reads 0.98 and 1.01 (eight draws: 0.95 to 1.01 and 0.91 to 1.08). Scored from a single 100 ns trajectory per peptide, as MDGen is in Exp 24, two replicas of the free generator read 0.80 and 0.94, where a correct model reads 1.06 (0.96 to 1.12) with an error of 0.30 (`pep4/exp20_external.py`).

**Slowest relaxation time of a unit at a 500 ps lag, rollout / MD** (units resolved at that lag)

| Torsion (units) | MD, first / second 50 ns | Same model | Context prior, memoryless | Context prior, analog | Structure classifier, analog | Anchored, analog | Free analog |
|---|---|---|---|---|---|---|---|
| psi (13) | 1.28 | 1.10 | 0.56 | 0.60 | 1.22 (1.00 to 1.36) | 0.82 (0.76 to 0.87) | 1.40 |
| chi1 (277) | 0.94 | 0.95 | 0.86 | 0.85 | 0.97 (0.94 to 0.99) | 0.88 (0.88 to 0.89) | 0.96 |
| chi2 (46) | 0.91 | 0.90 | 0.69 | 0.71 | 0.71 (0.67 to 0.75) | 0.76 (0.74 to 0.78) | 0.89 |

**Transitions in 100 ns, MD / rollout**

| Torsion (transitions in MD) | Same model | Context prior, analog | Structure classifier, analog | Anchored, analog | Free analog |
|---|---|---|---|---|---|
| phi (814) | 1.00 | 1.07 | 2.30 (2.07 to 2.62) | 1.08 (1.08 to 1.09) | 1.12 |
| psi (1,724) | 0.97 | 0.99 | 1.62 (1.48 to 1.84) | 1.00 (0.99 to 1.01) | 1.02 |
| chi1 (71,982) | 1.00 | 0.99 | 1.08 (1.07 to 1.09) | 0.99 | 1.01 |
| chi2 (64,861) | 1.00 | 1.01 | 0.96 (0.95 to 0.97) | 1.01 | 1.02 |
| chi3 (38,672) | 1.00 | 1.00 | 0.94 (0.92 to 0.94) | 1.00 | 1.00 |
| chi4 (13,530) | 0.99 | 1.00 | 0.93 (0.92 to 0.94) | 1.00 | 1.01 |

Per-unit deviance of the counts (lower is better; same model 0.7 to 1.1): context prior 1.8 to 1.9 (phi), 7.4 to 7.7 (psi), 1.7, 4.8, 1.1, 1.2 (chi1 to chi4); free analog 1.7, 11.6, 2.0, 4.8, 1.3, 1.4.

**Findings**

- **About two fifths of the gap at the peptide level was the memoryless generator.** With the same layer and the same rates, giving the generator the previous frame moves the peptide timescale from 0.63 to 0.80 of MD and the error from 0.54 to 0.39 on the fresh peptides (a correct model: 1.11 and 0.28), and from 0.54 to 0.74 on the test peptides (a correct model: 1.09). That closes 35 to 45% of the gap on both sets.
- **The generator without any layer is the closest row on both sets of peptides, and is 10 to 20% too fast.** Its median ratio is 1.01 on the fresh peptides and 0.92 on the test peptides, where a correct model reads 1.11 (0.98 to 1.17 over eight draws) and 1.09 (1.01 to 1.13): 0.91 and 0.84 of the correct-model value, below every draw on the test peptides and below seven of eight on the fresh ones. On the rehearsal peptides it reads 0.83 against 1.08. Single trajectories on the test peptides read 0.80 and 0.94 against 1.06 (Exp 24). The first version of this section called it unbiased on the strength of one low draw of the correct-model row. Its unit relaxation times at 500 ps are inside the correct-model range: chi1 0.96 and 0.99 (range 0.94 to 1.01), chi2 0.89 and 0.94 (0.88 to 1.08), at the lower edge on the fresh peptides. Transition totals, MD / rollout: side chains within 2% on both sets; psi 1.02 on the fresh peptides and 1.13 to 1.16 on the test peptides; backbone flips 1.12 on the fresh peptides (11% too few, about twice the sampling error) and 0.97 to 0.99 on the test peptides. Its error at the peptide level (0.39) cannot be told apart from the anchored classifier's with the same generator (0.34).
- **With a 50 ps layer on top the rollout is faster on both sets; the cause was not isolated.** Peptide ratio 0.80 to 0.87 with a layer against 1.01 without on the fresh peptides, and 0.74 to 0.79 against 0.92 on the test peptides. On chi2 at 500 ps the layers read 0.71 to 0.76 against 0.89 on the fresh peptides; on the test peptides 0.74 to 0.79 (context prior, plain classifier) and 0.84 to 0.92 (anchored classifier) against 0.94. Two explanations are open: the layer fixes the next state without the memory the frame carries, or the neighbours come from a smaller pool once the next state is fixed. The structure classifier does see the frame, so the first cannot be the whole story for that row.
- **Anchoring is confirmed on fresh peptides.** The plain classifier has less than half of MD's backbone flips (2.07 to 2.62) and is 3 to 9% off on the side chains; anchored it is at 1.08 on flips, 1.00 on psi and within 1% on the side chains.
- **Rehearsal only: a history layer does not separate from the other rows.** On the 40 held-out training peptides the anchored history layer of Exp 22 with the analog generator reads 0.89 (0.86 to 0.94 over three seeds, error 0.31 to 0.33), against 0.80 (0.76 to 0.83) for the anchored classifier without history and 0.83 (error 0.34, one rollout seed) for the free generator; a correct model reads 1.07 (0.24) there (`exp23_runs/dev_history.txt`). Thirty resolved peptides: differences of this size are not resolved, and the cost of a layer seen on the other two sets (0.80 against 0.83) is itself absent here. Not a clean hold-out for the classifiers, and not run on the fresh peptides.
- **Per-unit rates are where the free generator is weaker.** Its deviance is above the context prior's on psi, chi1, chi3 and chi4. It knows the residue type and position only; the context prior also knows the neighbours.

**What this means for the method.** A stored-pairs generator with nothing trained reads 0.84 to 0.91 of what a correct model reads for the peptide timescale on unseen peptides (1.01 and 0.92 of MD, against 1.11 and 1.09), where the memoryless layers read 0.50 to 0.57, and a discrete layer at this step made it faster. The kinetic layer of Exp 18 to 20 was therefore not the route to the long timescales here (tetrapeptides, torsion space, one stand-in generator, one rollout seed); what survives of it is the anchoring of event totals, and the pooled rate model as a calibration target. Exp 24 measures MDGen through the same read-out. The procedure is the analog Markov chain of climate science (Yiou 2014; Miloshevich et al., arXiv 2307.09060), and nearest-neighbour propagation of MD data exists for single systems (data-driven Langevin equation, Hegger & Stock 2009). Its use across molecules, as an emulator or as a baseline for one, was not found (HANDOFF, novelty check of the analog generator).

**Caveats**

- Torsions only, and each residue is drawn independently of the others given its own previous frame, so coupling between residues is absent. Tetrapeptides in the same solvent and force field as the stored pairs; nothing here says it carries to proteins.
- The analog generator copies real MD frames, so its frames are valid by construction. A trained generator has no such guarantee, and none was tested.
- One rollout seed for the free generator and the context prior. Bootstrap intervals over peptides for the free generator: 0.89 to 1.24 on the fresh peptides and 0.78 to 1.02 on the test peptides (audit). A median moved from 1.01 to 1.09 when 15 peptides changed slightly, so differences under about 0.1 between rows are not resolved.
- **Does it replay its library? No (audit).** 9.8% of steps continue the pair drawn the step before, the mean run along one stored trajectory is 1.11 steps and the longest 350 ps. Forbidding the continuing pair moves the peptide ratio from 1.01 to 0.94 on the fresh peptides and from 0.92 to 0.87 on the test peptides, and unit times by 0.03 at most. No test or validation sequence is in the library and no pair crosses a trajectory boundary. Removing library peptides that share three of four residues with the evaluated one (17 fresh and 14 test peptides have such neighbours) changes those peptides by a factor of 1.07 (0.99 to 1.23) and 1.03 (0.95 to 1.10).
- Psi rests on 13 units and its MD halves disagree (1.28).
- Backbone flips still have no reference time.

## Exp 24: MDGen through the same read-outs, next to the analog generator (100 test peptides)

The first trained emulator scored in this project. MDGen's published forward-simulation model (Jing et al. 2024; repository commit `81482a403b`, checkpoint `forward_sim.ckpt`) generated one 100 ns trajectory for each of its 100 test tetrapeptides, started from the first MD frame, as ten chained 10 ns windows. It ran on a laptop CPU with the published sampler unchanged (`cluster/mdgen_local_cpu.sh`, about 20 minutes per peptide; the edits are the device, a seed, skipping finished peptides and the two fixes in `cluster/README.md`). The analog generator of Exp 23 was run for the same peptides, two independent 100 ns trajectories each. All three were converted to torsions and scored by one tool against the same MD (`pep4/exp20_external.py`, via `cluster/score_mdgen_local.sh`; results in `pep4/exp24_runs/`). Everything is read every 50 ps.

**Peptide slowest timescale, generated / MD** (67 of 100 peptides resolved; brackets are bootstrap 95% intervals over peptides, and for the first row the spread over eight draws, `pep4/exp24_runs/null/summary.txt`)

| Source | Median ratio | Median absolute log error |
|---|---|---|
| A correct model, eight draws (one analog trajectory scored against another as the reference; 71 to 85 peptides) | 1.06 (sd 0.05; 0.96 to 1.12) | 0.30 (sd 0.04; 0.24 to 0.36) |
| MDGen | 0.83 (0.68 to 0.98) | 0.39 (0.30 to 0.49) |
| Analog generator, replica 1 | 0.80 (0.73 to 0.92) | 0.35 (0.30 to 0.46) |
| Analog generator, replica 2 | 0.94 (0.81 to 1.12) | 0.41 (0.26 to 0.57) |

Intervals, paired differences and correlations: `pep4/exp24_intervals.py`, output in `pep4/exp24_runs/intervals.txt`. Paired over peptides, the mean of MDGen's absolute log error minus the analog generator's is +0.02 (-0.09 to +0.13) against replica 1 and -0.03 (-0.13 to +0.08) against replica 2; MDGen's log ratio minus the analog generator's has a median of -0.02 (-0.18 to +0.15) and -0.17 (-0.30 to -0.05). The per-peptide log ratios of MDGen and the analog generator correlate at 0.60 to 0.65, and those of the two analog replicas at 0.72: 60 to 70% of the variance of a per-peptide log ratio is common to two sources. That is what is expected if the 50 ns MD reference dominates the error; a bias on particular peptides that both generators share is not excluded.

**Per torsion** (transitions: MD / generated, above 1 means too few generated; relaxation times: generated / MD, median over units, below 1 means too fast)

| | MDGen | Analog, replica 1 | Analog, replica 2 | MD, second 50 ns scored against the first |
|---|---|---|---|---|
| phi transitions (275 units) | 1.15 | 0.97 | 0.99 | 1.00 |
| phi transitions counted at a 500 ps lag | 1.34 | 0.89 | 0.92 | 0.97 |
| psi transitions (55 units) | 1.23 | 1.16 | 1.15 | 0.97 |
| chi1 transitions (347 units) | 0.95 | 1.00 | 1.00 | 1.01 |
| chi2, chi3, chi4 transitions | 0.99, 1.00, 1.01 | 1.01, 1.01, 1.01 | 1.01, 1.00, 1.01 | 1.01, 0.99, 1.02 |
| chi1 time at 50 ps (347 units) | 0.86 | 1.02 | 1.04 | 1.00 |
| chi1 time at 500 ps (272 units) | 0.84 | 0.95 | 0.94 | 0.94 |
| chi2 time at 50 ps (182 units) | 0.93 | 1.02 | 1.03 | 1.03 |
| chi2 time at 500 ps (57 units) | 0.90 | 0.96 | 0.97 | 1.12 |
| psi time at 50 ps (26 units) | 0.83 | 1.29 | 1.22 | 1.11 |
| psi time at 500 ps (21 units) | 0.68 | 0.75 | 0.84 | 1.11 |
| chi3, chi4 time at 50 ps | 1.03, 0.94 | 1.03, 1.03 | 1.02, 0.99 | 0.93, 0.98 |

**Findings**

- **At the peptide level MDGen and the analog generator cannot be told apart with one MDGen run, and both are too fast.** Medians of 0.83 against 0.80 and 0.94, errors of 0.39 against 0.35 and 0.41, overlapping intervals; MDGen reads lower than analog replica 2 on the same peptides (interval -0.30 to -0.05 in the log) and the same as replica 1. A correct model reads 1.06 (0.96 to 1.12 over eight draws): MDGen and analog replica 1 are below every draw and replica 2 is just below the lowest. Both are probably 10 to 25% too fast; too slow is excluded. MDGen is not the 30 to 50% too fast of the memoryless layers in Exp 20.
- **MDGen's chi1 relaxes about 15% too fast. This is the firmest result here.** 0.86 at 50 ps (bootstrap over peptides 0.82 to 0.87) and 0.84 at 500 ps (0.81 to 0.87), where a correct model reads 1.00 with a spread of 0.02; chi1 transitions 0.95 (0.94 to 0.97). The audit found it at lags of 100 and 200 ps, at MDGen's own 10 ps frames (0.85 to 0.90), with core-set states, in both halves and for every residue type. The analog generator is at 1.02 to 1.04 at 50 ps and 0.94 to 0.95 at 500 ps (0.88 to 1.01), against a correct-model 0.99 (spread 0.01 to 0.03): within the noise at 50 ps, borderline at 500 ps.
- **Chi2: MDGen is 7% too fast at 50 ps** (0.93, 0.88 to 0.96; a correct model 1.00 with a spread of 0.02; 182 units) against 1.02 to 1.03 for the analog generator. At 500 ps (57 units) MDGen's 0.90 has an interval of 0.82 to 1.05 and is not resolved.
- **Backbone flips: MDGen's deficit is resolved only at a 500 ps lag.** At 50 ps MD has 1.15 times MDGen's flips, with an interval over peptides of 0.95 to 1.40 and a correct-model spread of 0.07; read every 10 ps the ratio is 0.95, and half of the deficit is in the first 10 ns window. Counted at a 500 ps lag it is 1.34 (1.09 to 1.67) and stands. The analog generator is at 0.97 to 0.99 and 0.89 to 0.92; neither is resolved. Flips have no reference time here.
- **Psi: MDGen has 19% too few transitions** (1.23, against a correct-model spread of 0.10: a little over two spreads), the analog generator 13 to 14% (one and a half spreads, not resolved). Psi relaxation times are not resolved for either: 26 units at 50 ps and 21 at 500 ps, a correct-model spread of 0.08 to 0.10, and the two point in opposite directions at 50 ps (MDGen 0.83, analog 1.22 to 1.29).
- **State populations: MDGen is slightly closer** to MD than the analog generator on phi and chi1 (total-variation distance lower by 0.016 and 0.012, intervals exclude 0; audit). "Closer per torsion" holds for the kinetics, not for the populations.
- **The comparison is not symmetric.** MDGen was trained on 3,109 peptides at 10 ps, generates all heavy atoms and whole 10 ns windows jointly, and is used as published. The analog generator uses 400 of those peptides with nothing trained, is read at its own 50 ps step through states fitted on its own library peptides, copies real MD frames (so every frame is valid by construction), draws every residue independently, yields torsions only, and had its neighbour count chosen in a rehearsal.

**Caveats**

- One MDGen trajectory per peptide and one run; MDGen-against-MDGen spread was not measured (the analog replicas differ by 0.14 in the peptide ratio). A second run is in progress.
- The correct-model draws use an analog trajectory as the reference, not MD: a stand-in for the noise of the read-out, since no second 100 ns of MD exists for these peptides. The per-torsion correct-model spreads quoted above are from the same eight draws.
- Consecutive 10 ns windows of MDGen share a frame (each starts by regenerating the last frame of the one before), so 9 of the 10,000 frames are near-duplicates; removing them moves chi1 from 0.86 to 0.85 (audit).
- The per-torsion numbers here are not comparable with those of Exp 23 and 25: this tool takes both MD halves as the reference and selects units on them, the rollout code takes the second half.
- Torsions only. MDGen generates all heavy atoms and is scored here on its torsions alone; the analog generator produces nothing else, draws each residue independently, and was not tested beyond tetrapeptides.
- These test peptides were used earlier in the project to design the layers (not the analog generator, and not MDGen). The states of the per-torsion read-out come from the 400 training peptides.
- Read every 50 ps; MDGen's frames are 10 ps apart and anything faster than 50 ps is not looked at.
- The first 20 finished peptides were scored once as a progress check (`exp24_runs/mdgen_rep0_first20.json`); the numbers above are all 100.
- **Correction (1 Jan 2027).** The saved analog trajectories stored the angles of the symmetric side chains (Phe, Tyr and Asp chi2, Glu chi3) already doubled, and the scoring tool doubled them again. These torsions have a single state, so no per-torsion row changed; the peptide-level rows of the analog generator did, slightly (0.78 and 0.93 became 0.80 and 0.94, the correct-model row 1.06 became 1.05 on 75 peptides). `exp23_analog.py --save` now stores the half angle, and the numbers above are from the corrected files.

## Exp 25: a trained generator with the analog generator's information

Is it the retrieval that makes the analog generator work, or what it is given? A network was trained on the pairs the analog generator copies from, to model the same conditional distribution: the next six torsions of a residue given its current six, its type and its position in the chain. It is rolled out the same way, every residue on its own, with no layer and no states (`pep4/exp25_trained.py`).

- **Model.** Autoregressive over the six torsions; each torsion is a categorical distribution over 72 bins of 5 degrees and the angle is drawn uniformly inside the bin. One network of three hidden layers of 512 units, about 0.6 million weights, maximum likelihood, 20,000 steps of 4,096 pairs: about five minutes on the laptop.
- **Data.** 360 of the 400 training peptides (2.9 million pairs); the other 40 give the held-out likelihood and the rehearsal. The analog row uses all 400 on the validation and test peptides, as in Exp 23.
- **Protocol.** One two-minute smoke test, one rehearsal on the 40 held-out training peptides with the settings above, then the validation and the test peptides with nothing changed. Two training seeds. Neither set is fresh: both had been scored by Exp 23 (the analog row is the same run as there).

**Peptide slowest timescale, rollout / MD** (median over resolved peptides; error = median absolute log ratio)

| Row | Rehearsal (30 peptides) | Validation (78) | Test (67) |
|---|---|---|---|
| A correct model, mean of eight draws (lowest to highest) | 1.08 (0.92 to 1.22) | 1.11 (0.98 to 1.17) | 1.09 (1.01 to 1.13) |
| Same model, the single draw | 1.07 (error 0.24) | 0.98 (0.28) | 1.13 (0.32) |
| Context prior, memoryless generator | 0.54 (0.67) | 0.63 (0.54) | 0.54 (0.66) |
| **Trained generator, two seeds** | 0.80, 0.87 (0.43, 0.37) | 0.96, 0.98 (0.30, 0.38) | 0.86, 0.86 (0.36, 0.34) |
| Analog generator | 0.83 (0.34) | 1.01 (0.39) | 0.92 (0.30) |

**Unit relaxation time at a 500 ps lag, rollout / MD** (median over units)

| | Validation: chi1 (277 units) | chi2 (46) | Test: chi1 (264) | chi2 (49) |
|---|---|---|---|---|
| A correct model, mean of eight draws (lowest to highest) | 0.98 (0.94 to 1.00) | 0.99 (0.88 to 1.07) | 0.98 (0.95 to 1.01) | 1.01 (0.91 to 1.08) |
| Context prior, memoryless generator | 0.86 | 0.69 | 0.92 | 0.76 |
| Trained generator, two seeds | 0.89, 0.92 | 0.86, 0.85 | 0.94, 0.94 | 0.89, 0.87 |
| Analog generator | 0.96 | 0.89 | 0.99 | 0.94 |

Transition totals, MD / rollout, for the trained generator: side chains within 2% on both sets; psi 1.00 to 1.03 (validation) and 1.07 to 1.09 (test); backbone flips 1.01 to 1.05 and 0.91 to 0.94. Per-unit deviance is the analog generator's within 15% on every torsion.

**Findings**

- **Retrieval is not what makes the analog generator work.** A small network trained for five minutes on the same pairs reads the same at the peptide level on all three sets (0.80 to 0.87 against 0.83, 0.96 to 0.98 against 1.01, 0.86 against 0.92); differences of this size are not resolved (Exp 23 caveats). Both are too fast: the trained generator reads 0.74 to 0.88 of a correct model across the three sets, the analog generator 0.77 to 0.91. What the two share is the input: the residue's own previous torsions as continuous values, with no discrete state layer in between.
- **The trained generator is a little faster on the side chains**: 3 to 7% below the analog generator on the chi1 and chi2 unit times at 500 ps on both sets, consistently in both seeds, and below the lowest correct-model draw on chi1 and chi2 of the fresh peptides and on chi2 of the test peptides, where the analog generator is inside the range. A binned, smoothed conditional loses some of what a copied real successor keeps. Two seeds and one model size; not tuned.
- **So the per-residue baseline does not need a database.** Either form is a candidate for the baseline a trained emulator is compared with: a table of stored pairs, or a network of 0.6 million weights.

**Caveats**

- Not a fresh test: see the protocol. The rehearsal is 30 peptides.
- Everything an independent-residue generator cannot do still applies (Exp 26), and the model was not tried with other sizes, bin widths or training lengths.
- The trained generator uses 360 peptides and the analog row 400 on the validation and test sets.

## Exp 26: what the timescale read-outs do not see: distributions and coupling between residues (100 test peptides)

Exp 24 compares timescales only, and the analog generator draws every residue on its own. This experiment measures the two things that comparison leaves out, on the trajectories of Exp 24: MDGen and the two analog replicas, one 100 ns each, against the MD of the 100 test peptides (`pep4/exp26_coupling.py`, results in `pep4/exp26_runs/test.txt`). Everything is read every 50 ps and in 50 ns pieces of 1,000 frames, so every comparison is between equal lengths.

**Torsion distributions.** Jensen-Shannon divergence (nats, 36 bins) between a torsion's histogram in 50 ns of a generated trajectory and in the other 50 ns half of the MD; median over torsions, and in brackets the share of torsions above twice the value the two MD halves give against each other.

| Torsion | n | MD, one half against the other | MDGen | Analog, replica 1 | Analog, replica 2 |
|---|---|---|---|---|---|
| phi | 300 | 0.009 | 0.019 (40%) | 0.019 (42%) | 0.020 (40%) |
| psi | 300 | 0.016 | 0.026 (32%) | 0.031 (37%) | 0.028 (29%) |
| chi1 | 366 | 0.013 | 0.016 (18%) | 0.016 (20%) | 0.016 (24%) |
| chi2 | 286 | 0.011 | 0.012 (10%) | 0.013 (15%) | 0.013 (15%) |
| chi3 | 95 | 0.010 | 0.011 (0%) | 0.010 (3%) | 0.010 (2%) |
| chi4 | 43 | 0.008 | 0.009 (7%) | 0.009 (9%) | 0.009 (9%) |
| all | 1,390 | 0.012 | 0.015 (22%) | 0.016 (26%) | 0.016 (25%) |

**Coupling between residues.** Mutual information (nats, 6 bins of 60 degrees per torsion) between two torsions of different residues, minus the value the same two series give after a circular time shift of one of them, which is what two independent series of that length and memory read. 7,222 pairs in 100 peptides.

| Source | Mean per pair | Adjacent residues | Further apart | Share of the MD total (95% over peptides) |
|---|---|---|---|---|
| MD, one half against the other | 0.0034 | 0.0051 | 0.0013 | 1.01 (0.82 to 1.26) |
| MDGen | 0.0022 | 0.0036 | 0.0004 | 0.65 (0.55 to 0.76) |
| Analog, replica 1 | -0.0001 | -0.0001 | 0.0000 | -0.02 (-0.08 to 0.04) |
| Analog, replica 2 | 0.0002 | 0.0001 | 0.0002 | 0.05 (-0.01 to 0.11) |

The 361 pairs with the most coupling in the first 50 ns of MD (5% of all pairs; mostly chi1, phi and psi of adjacent residues), read on a second 50 ns: MD 0.018 (0.014 to 0.021), MDGen 0.013 (0.010 to 0.016), the analog generator 0.000 to 0.001. The pairs are picked on one half and read on the other; read on the half they were picked on they give 0.046, which is the selection and not the coupling.

**Findings**

- **Coupling between residues is where MDGen is ahead.** It reproduces about two thirds of the coupling MD has between torsions of different residues (0.65, 0.55 to 0.76); the analog generator has none, by construction. This is the first read-out in the project on which the trained all-atom model clearly beats the stored-pairs generator.
- **The coupling is small in these peptides.** The mean over pairs is 0.003 nats and the most coupled twentieth of the pairs average 0.02 nats. A generator that ignores it entirely loses little on a tetrapeptide, which is why Exp 23 and 24 could not see the omission. Nothing here says how that changes with chain length.
- **Torsion distributions are about equally good.** Both are above the floor, most on phi and psi (twice the MD value in 30 to 40% of torsions); MDGen is a little closer on psi. The analog generator's distributions come from the same residue type in other peptides, MDGen's from a trained model; neither has seen the peptide.

**Caveats**

- One run of each generator; binned mutual information at 60 degrees sees coupling between basins and little of the coupling inside one.
- The correlation over pairs between the coupling in two MD halves is only 0.25 (MDGen against MD: 0.31): single pairs are not resolved at 50 ns, only sums over many pairs are.
- The states are not used here. Symmetric side chains are read at the doubled angle, as everywhere else.
- The same 100 test peptides as before; nothing was tuned on this read-out, and it was run once (a first version picked the most coupled pairs on the data it then reported; corrected before anything was written down; a second correction removed a double doubling of the symmetric side-chain angles, see Exp 24).

## Exp 27: the trained generator with its neighbours as context (100 test peptides)

Exp 26 showed what a per-residue generator lacks. Here the network of Exp 25 also sees the residues next to it, in two versions (`pep4/exp25_trained.py --neigh past` and `--neigh chain`):

- **past**: the current torsions and the type of the residue before and the residue after. Residues are still drawn independently given the previous frame.
- **chain**: the same, and also the new torsions of the residue before, with the residues drawn in order along the chain. This lets two neighbours move together within one 50 ps step.

Same network size, data, training length and rollout as Exp 25; nothing else changed. Rehearsed once on the 40 held-out training peptides, then run once on the test peptides, the only set on which MDGen can be scored. Two training seeds; two 100 ns trajectories of seed 0 were saved and scored with the tools of Exp 24 and 26 (`pep4/exp27_runs/`, `pep4/exp26_runs/test_trained.txt`, `pep4/exp25_runs/test_past.txt`, `test_chain.txt`).

Held-out likelihood (nats per torsion, lower is better): 2.878 to 2.881 without neighbours, 2.860 to 2.863 with past, 2.848 to 2.851 with chain; the gain is on phi and psi.

| Test peptides | A correct model | MDGen | Analog | Trained, no neighbours | Trained, past | Trained, chain |
|---|---|---|---|---|---|---|
| Peptide timescale / MD, rollout read-out (8 replicas; two seeds) | 1.09 (1.01 to 1.13) | not available | 0.92 | 0.86, 0.86 | 1.01, 0.98 | 1.00, 0.98 |
| Peptide timescale / MD, one trajectory (two replicas) | 1.06 (0.96 to 1.12) | 0.83 | 0.80, 0.94 | 0.88, 0.79 | 0.91, 1.07 | 0.91, 0.86 |
| Share of MD's coupling between residues | 1.01 (0.81 to 1.26) | 0.63 (0.54 to 0.74) | -0.02 | 0.00 | 0.50 (0.40 to 0.62) | 0.67 (0.56 to 0.80) |
| Distribution of phi, Jensen-Shannon divergence | 0.009 | 0.019 | 0.019 | 0.019 | 0.018 | 0.016, 0.015 |
| Distribution of psi | 0.016 | 0.026 | 0.031 | 0.030 | 0.026 | 0.024, 0.023 |
| Backbone flips at a 500 ps lag, MD / generated | 1.00 (spread 0.07) | 1.34 | 0.89, 0.92 | 0.87, 0.82 | 0.88, 0.95 | 0.93, 0.97 |
| psi transitions at a 500 ps lag, MD / generated | 1.00 (spread 0.07) | 1.17 | 0.83, 0.78 | 0.73, 0.77 | 0.82, 0.78 | 0.88, 0.88 |
| chi1 relaxation time at 50 ps | 1.00 (spread 0.02) | 0.86 | 1.02, 1.04 | 0.99, 1.01 | 0.97, 0.95 | 0.98, 0.93 |
| chi1 relaxation time at 500 ps | 0.99 (spread 0.01) | 0.84 | 0.95, 0.94 | 0.91, 0.89 | 0.94, 0.89 | 0.91, 0.88 |

Rows three to nine are from single trajectories through the tools used for MDGen; the first row is the rollout read-out of Exp 20 to 25, which MDGen does not have.

**Findings**

- **Neighbour context gives a per-residue network the coupling MDGen has.** The chain version reproduces 0.67 of MD's coupling between torsions of different residues (0.56 to 0.80, the same in both replicas) against 0.63 (0.54 to 0.74) for MDGen and zero without neighbours. Seeing only the neighbours' previous frame gives 0.50.
- **It also moves the backbone.** Distributions of phi and psi get closer to MD than MDGen's, and the excess of backbone transitions at a 500 ps lag shrinks (flips from 13 to 18% too many to 3 to 7%; psi from about 25% to 12%).
- **The peptide timescale moves up in the rollout read-out and is not resolved in single trajectories.** With eight replicas both neighbour versions read 0.98 to 1.01 in both seeds, against 0.86 without neighbours, 0.92 for the analog generator and 1.09 (1.01 to 1.13) for a correct model: about 0.9 of a correct model, up from 0.8. Single trajectories of the same networks read 0.86 to 1.07, where MDGen reads 0.83 and a correct model 1.06 (0.96 to 1.12); at that noise no generator here is separated from another. The rehearsal (30 peptides) did not separate them either: 0.84 to 1.00 and 0.87 to 0.92 against 0.80 to 0.87, with a correct model at 1.08 (0.92 to 1.22).
- **Side chains stay a little fast.** Chi1 at 500 ps reads 0.88 to 0.94 for every trained version, against 0.99 for a correct model, 0.94 to 0.95 for the analog generator and 0.84 for MDGen. Neighbours do not fix this; it is the trained network's own shortfall (Exp 25).
- **Taken together:** a network of 0.6 million weights with a three-residue window, trained for a few minutes on 360 peptides, is level with or closer to MD than the published MDGen model on every read-out in this table, in torsion space, on tetrapeptides.

**Caveats**

- Torsions only. MDGen produces all heavy atoms, which this does not, and a set of torsions does not guarantee a clash-free structure.
- Tetrapeptides: a three-residue window covers most of the chain, so this says nothing yet about longer chains, which is where a local model has to be tested.
- One MDGen run; the test peptides are not a fresh set for this project, and Exp 26 was read on them before Exp 27 was designed. Nothing was tuned on them: one rehearsal, one test run per version.
- 360 training peptides against MDGen's 3,109; read every 50 ps, the step this network was trained at and MDGen was not.
- Two training seeds and, for the single-trajectory rows, two replicas of one seed.

## Caveats

- 2D toys with tiny emulators, and one 22-atom molecule in implicit solvent (Exp 17); nothing here is a protein result.
- Exp 17: stratified starts, not equilibrium sampling; small networks on internal coordinates; the slow coordinate is known and two-dimensional, which favours grid counting; Exp 17b and 17c were designed after seeing Exp 17.
- Two to four seeds per setting and no error bars. Some statements rest on one run (the long run in Exp 12). All seeds of a system draw their training bursts and evaluation starts from one reference data set, so they are not fully independent; at the high barrier they overlap by about 30%. Exp 16 is the exception: independent data per seed, five seeds.
- Sampling noise of the slow timescale is about 10% for the 100k to 200k transition sets and about 20% at the high barrier. Differences smaller than that between methods mean nothing.
- Read-outs differ in bias. Short-lag grid read-outs are low (MD reads 0.83 at lag 0.1 on the three-well grid). Flow models read slower with fewer Euler steps (Exp 13). Dropping rarely visited cells biases high-barrier read-outs (Exp 12); `ghm_common.py` no longer drops cells, but the Exp 12 high-barrier files were made with the mask.
- Settings were chosen after seeing results in several places (number of states in Exp 10, horizon and burst length at the high barrier in Exp 12).
- The estimators in Exp 2 and 6, the loss in Exp 7, the likelihood layer in Exp 10, sample bootstrapping in Exp 13, the generator in Exp 14 and the labelling in Exp 15 are first attempts, so a failure rules out that version, not the idea.
- Prior-work statements in the experiment sections come from abstracts, summaries and a few full texts. A full-text check of the closest papers was done on 28 Dec 2026; its results are in `HANDOFF.md` ("Literature check"), and the statements it overturned are marked "Correction" above.

## Audit (three independent reviews of Exp 9 to 15)

One review checked the code, one checked every table and claim against the result files, one checked novelty and the prior-work statements. Outcome:

- **Code**: the n-step target, the eigenvalue mapping, velocity bootstrapping, the energy score and the rate estimator are implemented as specified (checked against an exact small Markov chain). Table entries match the result files.
- **Wrong and now corrected**: handicapped classical and emulator baselines (Exp 12, 15); cell mask at the high barrier (Exp 12); too few Euler steps when sampling flow models (Exp 13, probably also Exp 4, 7, 9); a peak cut that lost a well (Exp 15); a wrong explanation of the jump model's bias (Exp 15); several over-strong sentences (Exp 9 to 11, 14).
- **Novelty**: no generative geometric-horizon emulator for molecular dynamics was found. The method itself is a transfer of known parts: the model class (Janner et al. 2020), the n-step target (Wiltzer et al. 2024) and velocity bootstrapping (Farebrother et al. 2025). Closest in molecular dynamics: Kolmogorov-Chapman Maps (Nov 2026; bootstrapped consistency from unordered samples plus the force field), temporal-difference estimation of committors and passage times from short trajectories (Strahan et al. 2023; Cheng and Weare 2024), and resolvent learning (Kostic et al. 2025).
- **Rerun afterwards**: the high-barrier comparison (Exp 16). The geometric-horizon model has no advantage there either.
- **Not rerun**: Exp 4, 7 and 9 with more Euler steps; Exp 10 with a held-out read-out; Exp 14 to convergence.
