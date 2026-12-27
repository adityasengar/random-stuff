# Generative protein dynamics: exploration

Toy experiments to choose a research direction. All use the same test bed:

- **"MD"**: overdamped Langevin dynamics in a 2D potential. Default is a three-well potential (slowest relaxation time about 89 time units, second about 2.2).
- **"Emulator"**: a small neural network trained to sample `x(t + lag)` given `x(t)`. Two classes: a mixture-density network and a flow-matching model.
- **Kinetics**: implied timescales from a grid Markov state model, same grid and lag for MD and emulator. "Ratio" means emulator timescale divided by MD timescale; 1.0 is correct.

Run `make_reference.py` first, then any experiment. Variants: `BETA=4 TAG=_hb` (high barrier), `POT=two_slow TAG=_2s` (two slow processes). Reference data files are not committed; regenerate them.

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

## Exp 9: emulator with an explicit kinetic layer

`POT=two_slow TAG=_2s`. The transition density is factorised as `p(y|x) = sum_j K(j|x) G(y|x,j)`: a kinetic layer `K` picks the destination state, a conditional generator `G` produces the landing position. Kinetics are measured on a regular grid that is independent of the k-means states the layer uses. 30k pairs, 6,000 optimisation steps, four seeds. Ratios to MD for the slow (29.2) and second (5.41) timescales.

| Model | Slow timescale, per seed | Second timescale, per seed | Mean abs. log error (slow / second) |
|---|---|---|---|
| Classical fine-grid MSM | 1.00, 1.00, 1.09, 1.01 | 1.01, 0.99, 1.03, 0.97 | 0.02 / 0.02 |
| Monolithic mixture-density | 0.90, 0.90, 0.94, 0.92 | 0.96, 0.94, 0.98, 0.93 | 0.09 / 0.05 |
| Monolithic flow-matching | 1.37, 1.47, 1.49, 1.37 | 1.33, 1.31, 1.41, 1.29 | 0.36 / 0.29 |
| Layer: lookup on 100 states + mixture-density generator | 0.93, 0.92, 1.00, 0.95 | 0.98, 0.95, 1.00, 0.94 | 0.05 / 0.04 |
| Layer: neural head on 10 states + mixture-density generator | 0.95, 0.97, 1.00, 0.97 | 0.99, 0.96, 1.01, 0.93 | 0.03 / 0.03 |
| Layer: neural head on 10 states + flow-matching generator | 0.95, 0.98, 1.02, 0.98 | 0.99, 0.98, 1.03, 0.96 | 0.03 / 0.03 |

Long rollouts: the factorised mixture-density model stays at 0.94 to 1.01 on the slow timescale; the factorised flow model drifts to 1.02 to 1.11; the monolithic flow model drifts to 1.51 to 1.70.

Control demo: the lookup layer was tilted so that its own slow timescale should change by a chosen factor, and the emulator's output was then measured.

| Requested change | Predicted (slow / second) | Measured, four seeds (slow) | Measured (second) |
|---|---|---|---|
| x1.5 | 1.50 / 1.06 | 1.41, 1.43, 1.44, 1.41 | 1.05 to 1.06 |
| x0.67 | 0.67 / 0.90 | 0.68, 0.69, 0.70, 0.70 | 0.90 to 0.92 |

- With the kinetic layer, both generator classes land within about 3% on both timescales, close to the classical estimate. The dependence on generator class seen in Exp 4 and 7 mostly disappears for single steps.
- Editing the layer changes the emulator's kinetics roughly as predicted, with a shortfall of 4 to 6% on the slow-down.
- The classical estimate is still at least as accurate. The factorised emulator only earns its keep where no per-system state model exists (unseen proteins), which this toy cannot test.

Prior art for this design: Deep Generative MSMs (Wu et al., NeurIPS 2018) for single systems, and ProtWorld (arXiv 2612.18259, Dec 2026) for a transferable version with learned state codes, a policy over future codes and a conditional flow-matching generator.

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

- The likelihood-trained rate-matrix layer fails, and gets worse with more states. Sharing rates across lags did not help (0.48 with three lags against 0.50 with one).
- The same states trained with a variational score recover the slow timescale to about 5%, from lag-0.1 data, with 3 or 6 states. At lag 0.1 this is better than the 120-cell classical estimate (0.77 to 0.85).
- With 12 states the variational layer degrades (0.69 to 0.81 at lag 0.1). Not investigated.
- A monolithic lag-conditioned emulator rolled out from short steps is at 1.01 to 1.23 here; it is not far off in this toy.

Prior art: the per-system version of this layer (soft states, reversible matrix, likelihood or variational training) is Mardt et al., "Deep learning Markov and Koopman models with physical constraints" (MSML 2020), and VAMPnets (2018). The rate-matrix form across lags was not found in that line of work in a title-and-summary search.

## Ideas from other next-step-prediction fields

Title-and-summary search of weather, climate, video, world-model and reinforcement-learning work, with a check for each idea on whether it has reached molecular dynamics.

| Source field | Idea | Examples | Status in molecular dynamics |
|---|---|---|---|
| Reinforcement learning | Predict the state after a random, geometrically distributed horizon; train by bootstrapping from one-step data | gamma-models (2020), Temporal Difference Flows (2025), TD-Drift (2026) | Not found. Kolmogorov-Chapman Maps bootstrap across lags, but from the equations of motion, not from data. Tested in Exp 11 |
| Climate | A stable low-dimensional model of slow aggregates drives the high-dimensional emulator | CasEm (2026), Cohesion (2025) | Same pattern as the kinetic layer (Exp 9); ProtWorld, Deep Generative MSMs |
| Chaotic-system emulation | Train or correct rollouts so long-run statistics are preserved | DySLIM (2024), Thermalizer (2025) | Partly: Boltzmann priors for ITO cover the equilibrium distribution; nothing found for timescales |
| Video | Let the model choose when to predict: jump to the next predictable frame | Time-agnostic prediction (2019), Adaptive skip intervals (2018), SUNTA (2026) | Not found (emulator that outputs waiting time and next basin) |
| Weather | Train one-pass ensemble generators with proper scoring rules instead of diffusion | CRPS-LAM (2025), scoring-rule diffusion (2026) | Energy distance was used in Deep Generative MSMs (2018); not checked for recent emulators |
| Weather | Assimilate sparse observations into generated trajectories | Score-based data assimilation (2023), CRPS-Var (2026) | Not found for time-resolved experiments |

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

- Trained directly on long-horizon data, the geometric-horizon model gives the most consistent slow timescale of any emulator in this folder.
- Bootstrapped from one-step pairs at a short horizon it looked better than the plain one-step emulator trained on the same pairs. **Correction (Exp 12):** most of that gap is a read-out artefact. Reading any model on the grid at lag 0.1 carries the grid's own error (MD itself reads 0.83 that way); rolled out and read at lag 10 the plain emulator gives 0.88 to 0.95.
- Bootstrapped at a long horizon it is not stable: the answer moves from about 0.5 to about 1.2 with training length. Not converged, and no stabilisation was tried.
- Read-out check on true geometric-horizon data: 0.95 (gamma 0.9) and 0.99 (gamma 0.99).

## Exp 12: multi-step targets for the bootstrapped geometric-horizon emulator

Training data are bursts of n steps (step 0.1). For a source frame inside a burst, the target is a real later frame when the sampled horizon ends inside the burst, and otherwise a sample from the slowly updated model at the burst's last frame. Constant learning rate; the slowly updated model is evaluated at four checkpoints. Values are estimate / MD reference for the slow timescale. Per-run files are in `exp12_runs/`.

Read-out note: MD read on the same grid gives 0.83 at lag 0.1 and 0.99 at lag 10, so every model is compared at a long read-out (rolled out to 100 steps, or through the geometric horizon).

**Three-well (reference 92), 200k transitions, mean horizon 100 steps (gamma 0.99), three seeds**

| Model | 1-step data | 10-step bursts | 50-step bursts |
|---|---|---|---|
| Classical grid MSM at the longest lag in the burst | 0.71, 0.77, 0.88 | 1.03, 1.10, 1.06 | 1.54, 1.13, 1.16 |
| One-step emulator, rolled out 100 steps | 0.88, 0.95, 0.93 | 1.04, 0.93, 0.99 | not run |
| Multi-lag emulator, rolled out in steps of the burst length | n/a | 1.14, 1.07, 1.09 | not run |
| Geometric-horizon, final checkpoint | 1.02, 0.89, 0.99 | 1.02, 1.04, 1.04 | 1.15, 0.97, 0.99 |

Convergence of the geometric-horizon model over the four checkpoints (seed 0): 1-step data 0.35, 0.54, 0.91, 1.02; 10-step bursts 1.01, 0.96, 1.00, 1.02; 50-step bursts 1.09, 1.12, 1.14, 1.15. A run three times longer on 10-step bursts (another data draw) gave 0.98, 1.02, 1.06, 1.06, where the classical and multi-lag estimates from the same bursts read 1.22 and 1.27 (not rolled out).

**Two-slow-process system (reference 29.2 / 5.41), gamma 0.99, slow / second, three seeds**

| Model | 10-step bursts | 50-step bursts |
|---|---|---|
| Classical grid MSM at lag n | 1.14/1.01, 1.06/1.05, 1.00/1.01 | 1.12/1.04, 1.11/1.04, 1.07/0.98 |
| Multi-lag emulator read at lag n | 1.09/1.00, 1.06/1.06, 0.97/0.98 | 1.08/1.07, 1.09/1.10, 1.03/1.12 |
| Geometric-horizon, final checkpoint | 1.14/1.06, 1.07/0.98, 0.93/0.99 | 1.01/1.03, 0.97/1.05, 1.02/1.00 |

**High barrier (BETA=4, reference about 4600 with roughly 6% uncertainty; MD on the evaluation set reads 1.12), 4M transitions, two seeds**

| Model | 10-step bursts | 50-step bursts |
|---|---|---|
| Classical grid MSM at lag n | 0.88, 0.94 | 1.34, 1.46 |
| One-step emulator, rolled out 100 steps | 0.56, 0.71 | not run |
| Multi-lag emulator, rolled out to 100 steps | 1.07, 1.17 | 1.16, 1.83 |
| Geometric-horizon, mean horizon 100 steps | 0.89, 0.77 (checkpoints swing 0.9 to 1.45) | not run |
| Geometric-horizon, mean horizon 1000 steps | 0.86, 0.73 (still rising) | 1.06, 1.04 |

- Multi-step targets fix the instability seen in Exp 11: with bursts of 10 or more steps the estimate is at its final value from the first or second checkpoint and does not drift in a longer run.
- On the two easy systems the geometric-horizon model is as accurate as the best baseline, not clearly better. Everything that sees more than one step is within about 10%.
- At the high barrier the one-step emulator rolled out is 1.4 to 1.8 times too fast. The geometric-horizon model with 50-step bursts and a long horizon is the most accurate entry (1.04 to 1.06). A multi-lag emulator on 10-step bursts is close (1.07, 1.17) but erratic on 50-step bursts (1.16, 1.83).
- The geometric-horizon model with 10-step bursts is noisy or unconverged at the high barrier. It needs bursts that are not much shorter than a tenth of its horizon, or longer training.
- A geometric-horizon sample costs one model call; the rolled-out baselines need 2 to 100.
- Two seeds at the high barrier, three elsewhere; one small mixture-density model; no tuning.
- The high-barrier training sets contain only about 20 to 45 complete crossings (counted in Exp 15), so differences of 10 to 20% between methods there are within data noise. The one-step emulator being 1.4 to 1.8 times too fast is larger than that.

## Exp 13: geometric-horizon emulator in flow-matching form

Three-well, 10-step bursts, 200k transitions, mean horizon 100 steps, 60k training steps, two seeds. Values at the three checkpoints (estimate / 92). Per-run files in `exp13_runs/`.

| Training | Seed 0 | Seed 1 |
|---|---|---|
| Direct, on true long-horizon pairs (needs long trajectories) | 1.08, 1.06, 1.08 | 1.15, 1.10, 1.08 |
| Bootstrapped, target = finished sample of the slowly updated model | 9.22, 9.30, 8.37 | 7.97, 8.08, 8.68 |
| Bootstrapped, target = velocity field of the slowly updated model (TD2) | 0.94, 1.05, 1.05 | 0.91, 1.03, 1.09 |

- Bootstrapping the velocity field works and matches the direct model. Bootstrapping finished samples fails by a factor of about 9.
- The flow model sits about 5 to 9% slow even when trained directly, in line with the slow bias of flow emulators in Exp 4, 7 and 9.

## Exp 14: one-pass generator trained with the energy score

Same setting. Generator `y = x + net(x, noise)`, 8 samples per source. Per-run files in `exp14_runs/`.

| Training | Seed 0 | Seed 1 |
|---|---|---|
| Direct, on true long-horizon pairs | 1.55, 1.37, 1.05 | 1.47, 1.24, 1.07 |
| Bootstrapped on 10-step bursts | 2.86, 2.16, 2.40 | 2.18, 2.23, 1.86 |

- Trained directly it reaches about 1.05, but slowly (1.5 at a quarter of training).
- Bootstrapped it is about twice too slow and does not settle. Not usable as is.

## Exp 15: event-based jump model

Kinetics by counting core-to-core events over time at risk, the best case for an event-based emulator (no network error). Cores are found from the training frames. Frames before a burst first touches a core take the label of their basin. Three seeds; slow timescale ratio (slow / second for the two-slow system). Per-run files in `exp15_runs/`.

| System | Model | 10-step bursts | 50-step bursts | 200-step bursts |
|---|---|---|---|---|
| Three-well | Jump model | 1.31, 1.32, 1.36 | 1.23, 1.02, 1.09 | 1.01, 0.99, 1.01 |
| Three-well | Classical grid MSM at lag n | 1.03, 1.10, 1.06 | 1.54, 1.13, 1.16 | 1.12, 1.01, 1.19 |
| Two-slow | Jump model | 1.57/1.61, 1.56/1.70, 1.54/1.60 | 1.14/1.20, 1.15/1.20, 1.08/1.21 | 1.06/1.17, 1.05/1.17, 1.09/1.13 |
| Two-slow | Classical grid MSM at lag n | 1.14/1.01, 1.06/1.05, 1.00/1.01 | 1.12/1.04, 1.11/1.04, 1.07/0.98 | 1.16/2.51, 1.06/2.65, 1.14/2.84 |
| High barrier | Jump model | 2.07, 2.29, 4.83 | 2.17, 2.07, 1.50 | 0.99, 1.55, 1.24 |
| High barrier | Classical grid MSM at lag n | 0.88, 0.94, 1.41 | 1.34, 1.46, 1.10 | 1.03, 1.48, 1.28 |

- With bursts much longer than a crossing (200 steps) the jump model is the most accurate estimate of the slow timescale on the three-well system.
- With short bursts it is 1.3 to 4.8 times too slow: crossings that do not complete inside a burst are not counted. Discarding the unlabeled start frames instead of using basin labels makes it worse (2.3 to 8.0 at 10 steps).
- It needs state definitions, which is the part that does not transfer across proteins without a learned lens (ProtWorld).

## Caveats

- 2D toys with tiny emulators; nothing here is a protein result.
- Two to four seeds per setting; no error bars.
- The estimators in Exp 2 and 6 and the loss in Exp 7 are first attempts, so a failure rules out that version, not the idea.
