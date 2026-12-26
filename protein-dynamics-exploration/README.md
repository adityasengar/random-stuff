# Generative protein dynamics: exploration

Toy experiments to choose a research direction. All three use the same test bed:

- **"MD"**: overdamped Langevin dynamics in a 2D three-well potential (slowest relaxation time about 92 time units, second about 2.3).
- **"Emulator"**: a small mixture-density network trained to sample `x(t + lag)` given `x(t)`.
- **Kinetics**: implied timescales from a grid Markov state model, same grid and lag for MD and emulator.

Run order: `make_reference.py`, `exp1_emulator_bias.py`, `exp2_debias_with_md.py`, `exp3_calibrate_to_experiment.py` (about 5 minutes on 4 CPUs).

## Exp 1: does a learned emulator relax too fast? (idea C)

Ratio of emulator to MD slowest timescale (1.0 = correct; two seeds each).

| Lag | 3k training pairs | 30k | 300k |
|---|---|---|---|
| 0.1 | 0.54, 0.66 | 0.68, 0.75 | 0.88, 0.92 |
| 1 | 0.76, 0.75 | 0.74, 0.73 | 0.96, 0.99 |
| 10 | 0.93, 1.10 | 0.97, 0.93 | 0.99, 1.01 |

The emulator is too fast in 16 of 18 runs, and the bias grows as the lag shrinks and the data gets scarcer.

## Exp 2: correct a biased emulator with a small MD budget (idea A)

Emulator: lag 1, 30k pairs, slowest timescale 26% too fast. Relative RMSE of the slowest timescale over 60 trials; budget = number of short MD bursts.

| Estimator | 1,000 bursts | 5,000 | 25,000 |
|---|---|---|---|
| Emulator only | 0.26 | 0.26 | 0.26 |
| MD only (row estimator) | 0.51 | 0.19 | 0.08 |
| Control variate / prediction-powered | 0.32 | 0.21 | 0.11 |
| Emulator as prior, weight 1 | 0.17 | 0.15 | 0.16 |
| Emulator as prior, weight 0.2 | 0.60 | 0.14 | 0.08 |
| Emulator-guided burst placement | 0.42 | 0.20 | 0.08 |
| Oracle burst placement | 0.66 | 0.15 | 0.08 |

The control-variate estimator does not beat plain MD once the budget is moderate. Using the emulator as a prior helps only at the smallest budget and needs its weight tuned. The symmetrised MD-only estimator is not shown at small budgets because it breaks down on disconnected counts.

## Exp 3: calibrate the emulator to one "experimental" number (idea B)

Experiment = autocorrelation of a left/right probe at delay 30, taken from MD.

| Model | Slowest timescale | Second timescale | Held-out probe ACF at delay 5 |
|---|---|---|---|
| MD (truth) | 93.6 | 2.26 | 0.101 |
| Emulator | 69.0 | 2.23 | 0.091 |
| Maximum-caliber calibrated | 92.8 | 2.17 | 0.084 |
| Global time rescaling | 93.6 | 3.02 | 0.165 |

The minimal-change calibration fixes the slow timescale and leaves the fast one nearly intact; naive time rescaling fixes the slow one and breaks the fast one. The toy has only one slow process, so it cannot show whether calibration transfers to a second, unmeasured slow process.

## Exp 4: why is the emulator too fast, and do simple fixes work? (idea C follow-up)

Three-well system, lag 1, 30k pairs, three seeds. Emulator/MD ratio of the slowest timescale, single step (long rollouts agree within 0.08).

| Variant | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Mixture-density emulator (baseline) | 0.67 | 0.66 | 0.84 |
| Same, 10x more optimisation steps | 0.88 | 0.80 | 0.90 |
| Flow-matching emulator | 1.26 | 1.20 | 1.28 |
| Loss re-weighted by density^-0.5 | 1.14 | 0.77 | 0.91 |
| Loss re-weighted by density^-1 | 0.94 | 0.40 | 0.82 |
| Training starts spread uniformly in space | 1.23 | 1.54 | 0.88 |

- The direction of the error depends on the model class: the mixture-density emulator is too fast, the flow-matching emulator is too slow.
- About half of the baseline's bias was under-training.
- For the baseline (seed 0), the excess crossings come from starts near the barrier: crossing probability from `x in [-0.6, -0.3)` is 0.068 for the emulator against 0.024 for MD, while deep in the well it is not inflated.
- The simple fixes are not reliable: results swing from 0.40 to 1.54 across seeds.

## Exp 5: does calibration transfer to an unmeasured process? (idea B follow-up)

Run with `POT=two_slow TAG=_2s` (make the reference first). Two slow processes; only the x process is "measured". Relaxation times, three seeds.

| Model | Measured x process | Held-out y process |
|---|---|---|
| MD (truth) | 35.1 | 10.6 |
| Emulator | 29.5, 30.5, 30.6 | 9.9, 9.6, 10.1 |
| Maximum-caliber calibrated | 35.1 | 10.0, 9.6, 10.1 |
| Global time rescaling | 35.1 | 11.5, 10.8, 11.3 |

Calibration fixes the measured process and leaves the unmeasured one where the emulator had it. A third variant, one global noise scale fitted to the probe, could not match the probe at all within the range tried.

## Exp 6: Exp 2 again with a high barrier (idea A follow-up)

Run with `BETA=4 TAG=_hb`. Slowest timescale about 12,000 (estimated from only about 100 relaxation times of reference data, so itself noisy). The emulator is 3.6 times too fast (ratio 0.28).

| Estimator | 1,000 bursts | 5,000 | 25,000 |
|---|---|---|---|
| Emulator only | 0.72 | 0.72 | 0.72 |
| Control variate / prediction-powered | 0.73 | 0.71 | 0.65 |
| Emulator as prior, weight 1 | 0.51 | 0.59 | 0.62 |
| Emulator as prior, weight 0.2 | 0.69 | 0.72 | 0.57 |
| Row estimators (equilibrium, emulator-guided or oracle placement) | above 2 | above 7 | above 19 |

No estimator gets below 50% error with up to two relaxation times of MD. The row estimators are crude and unstable here, so this rules out these specific estimators, not the idea in general.

## Caveats

- 2D toy, low barrier, tiny emulator; nothing here is a protein result.
- Two or three seeds per setting; no error bars on the ratios.
- Exp 1 confounds training-set size with number of optimisation steps (see Exp 4).
