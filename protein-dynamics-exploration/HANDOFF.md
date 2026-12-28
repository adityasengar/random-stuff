# Handoff: generative protein dynamics exploration

Status on 28 Dec 2026. Read this first; `README.md` has every experiment with tables and caveats.

## Goal

A NeurIPS paper in generative protein dynamics. The main contribution should be a method (architecture or training), not a benchmark alone. A benchmark or dataset may accompany it. Resources: a GPU cluster and an M5 Pro MacBook (48 GB).

## The question being explored

Neural emulators learn to jump an MD system forward in time. Do they get the timing of slow, rare transitions right, and can a method make them?

Every result is reported as "emulator timescale divided by what MD reads through the same read-out". 1.0 is correct, below 1 is too fast.

## What was tried and how it ended

| Idea | Experiments | Outcome |
|---|---|---|
| Correct a biased emulator with a small MD budget | 2, 6 | Does not beat plain MD beyond the smallest budget. Dropped. |
| Calibrate the emulator to one measured rate | 3, 5 | Fixes the measured process, does not transfer to unmeasured ones. Parked. |
| Extra training loss on slow modes | 7 | Made emulators worse and more erratic. Dropped. |
| Train on targets resampled through a Markov model (MarS-FM style) | 8 | Faster and worse than a plain emulator in the toy. Dropped. |
| Geometric-horizon emulator, bootstrapped from short steps | 11, 12, 13, 16 | No advantage over a multi-lag emulator or a classical model, harder to train, parts already published. Dropped as headline method after the proper high-barrier test (Exp 16). |
| One-pass generator trained with the energy score | 14 | Not converged when trained directly, about twice too slow when bootstrapped. Two seeds only; not pursued. |
| Event-based jump model | 15 | Not better than a classical model on the same data. Dropped. |
| Kinetic layer: a small model picks the destination state, a generator draws the structure | 9, 10, 17 | The only idea left standing, in a narrower form. See below. |

## Findings that held up

- **A classical Markov model on the same data is as accurate as any emulator**, in the toy and on alanine dipeptide (1.00 to 1.04 there). Any method has to beat it or work where it cannot be built.
- **Plain emulators mis-time rare transitions.** One-step models are worst: 1.2 to 1.6 times too fast in the toy (Exp 16), 16 to 80 times too slow on alanine dipeptide (Exp 17). Multi-lag flows are fine in the toy and 1.5 to 2 times too slow on the molecule. The direction is not consistent, and the training loss does not show the error.
- **With a kinetic layer the generator follows the layer exactly**, so the slow timing is the layer's (Exp 17).
- **A learned layer is not good enough with about 70 observed exits** (1.15 to 1.41); early stopping on held-out data trades bias for noise (Exp 17b).
- **A counted layer matches the classical model** (1.01 to 1.06) and keeps it over 50 chained steps, with full structures (Exp 17c). It counts on torsions known to be the right coordinates, so this shows the generator does not spoil a correct kinetic model, nothing more.

## Where this leaves the method

The kinetic layer has no case as "a network that learns kinetics better". What remains is "Markov model plus conditional generator", which is close to Deep Generative MSMs, MarS-FM and ProtWorld. Novelty would have to come from how states and the layer are obtained on larger systems where no grid exists, and ideally across proteins.

## Next step (decides whether to continue this line)

Run a published emulator on real peptides and measure the same ratio: MDGen on 5 to 10 tetrapeptides. Instructions, including a Mac section, are in `cluster/README.md`; the analysis is `cluster/kinetics_ratio.py` (self-tested: returns 0.98, 0.47, 1.96 where 1, 0.5, 2 are expected).

- Mis-timing well outside the MD-against-MD spread: there is a target, and a kinetic layer or calibration method has something to fix.
- Ratios consistent with 1: drop this line and pick a different question.

MDGen generates 10 ns windows jointly, so a step-by-step model should be tested too before generalising. The MDGen steps were written from its README and scripts and have not been run.

## Mistakes already made, so they are not repeated

- Baselines were handicapped in early versions (fewer training steps, fewer pairs). Give every method the same data and budget, and always include the classical all-pairs model.
- A reference timescale from a short trajectory was 20% off. Compute references from long runs and pass MD through every read-out used.
- Dropping rarely visited grid cells biased high-barrier read-outs. `its_rows` in `ala2/ala_common.py` only drops closed sets with under 1% of counts.
- Symmetrised count matrices are wrong with stratified (non-equilibrium) starts; use row-normalised ones.
- Flow models read slower with too few sampler steps; check the step count.
- Seed-to-seed noise of a slow timescale is 10 to 20% at these data sizes. Use five seeds and do not read meaning into smaller differences.
- Exp 17 did not save model weights, so read-outs could not be redone. Exp 17c saves them; do the same from now on.

## What is and is not in the repository

In git (branch `claude/busy-davinci-ooabgw`, not merged, no pull request): all scripts, all result files (`*.json`, `exp*_runs/`), force-field parameters for alanine dipeptide, this note and the README.

Not in git, regenerate if needed:

- Toy reference trajectories: `python make_reference.py` (variants in the README).
- Alanine dipeptide data (`ala2/data/`, about 450 MB), in this order from `ala2/`: `python equil.py`, then `gen_data.py` for the five training sets and four reference runs, then `exp17_calib.py`. The exact commands were:
  ```
  for s in 0 1 2 3 4; do python gen_data.py train_s$s $s 384 128 400; done
  for c in 0 1 2 3; do python gen_data.py ref_$c $((100+c)) 448 64 1000; done
  RESAMPLE=1 python gen_data.py resample_0 200 448 64 1000
  python exp17_calib.py
  ```
  About five hours on four x86 cores. Random streams are seeded, but a different CPU may not give bit-identical trajectories, so expect the same statistics, not the same numbers.
- Model weights (`*.pt`).
- The conversation that produced this work. It is not stored anywhere a new session can read; this file and the README are the record.

## Running it

Python 3.13 was used with the versions in `requirements.txt`. OpenMM and openmmtools are only needed to re-check the force field (`python ala2/ff.py`); the simulator runs without them.

```
git clone https://github.com/adityasengar/random-stuff && cd random-stuff
git checkout claude/busy-davinci-ooabgw
cd protein-dynamics-exploration && pip install -r requirements.txt
python exp16_summary.py                 # toy high-barrier tables
cd ala2 && python exp17_summary.py      # alanine dipeptide tables
```
