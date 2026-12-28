# Handoff: generative protein dynamics exploration

Status on 28 Dec 2026. Read this first; `README.md` has every experiment with tables and caveats.

Updated the same day from a second session on the laptop: a full-text literature check (section "Literature check" below), corrected MDGen instructions, a corrected analysis script, and Exp 18 and 19 (rates across tetrapeptides, sections below).

## Goal

A NeurIPS paper in generative protein dynamics. The main contribution should be a method (architecture or training), not a benchmark alone. A benchmark or dataset may accompany it. Resources: a GPU cluster and an M4 Pro MacBook (48 GB).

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
- **With a kinetic layer the generator follows the layer exactly**, so the slow timing is the layer's (Exp 17). This holds on alanine dipeptide; ProtWorld reports 47% (tetrapeptides) and 4% (protein domains) success in reaching a requested rare state, so it is not general.
- **A learned layer is not good enough with about 70 observed exits** (1.15 to 1.41); early stopping on held-out data trades bias for noise (Exp 17b).
- **A counted layer matches the classical model** (1.01 to 1.06) and keeps it over 50 chained steps, with full structures (Exp 17c). It counts on torsions known to be the right coordinates, so this shows the generator does not spoil a correct kinetic model, nothing more.

## Where this leaves the method

The kinetic layer has no case as "a network that learns kinetics better". What remains is "Markov model plus conditional generator", which is close to Deep Generative MSMs, MarS-FM and ProtWorld. Novelty would have to come from how states and the layer are obtained on larger systems where no grid exists, and ideally across proteins.

After the literature check this narrows further. States shared across proteins exist (ProtWorld; Geng et al., arXiv 2606.14737). What was not found is the layer itself done properly: transition probabilities that are reversible and consistent across lags, estimated from few observed transitions with a prior pooled across proteins, with an uncertainty on the rate. ProtWorld's layer is a cross-entropy classifier, and it is about 30% too fast on tetrapeptides.

## Literature check (28 Dec 2026)

Three reviews read the closest papers in full text (methods and evaluation sections). Search tools: web search, Lacuna, SciSpace, PubMed; no keyword search of bioRxiv or ChemRxiv, so "not found" is bounded.

**The benchmark gap is narrowed, not closed.** "Nobody has scored emulator kinetics against MD" is false. Published slow-timescale numbers:

| Paper | Systems | Emulator / MD |
|---|---|---|
| ProtWorld (arXiv 2612.18259) | 100 test tetrapeptides (the MDGen set) | slowest implied timescale 2.8 to 2.9 ns against 4.1 ns, about 0.7 |
| ProtWorld | protein domains at 450 K, folded start | too slow: leaves about 50 ns late |
| PLaTITO (arXiv 2602.11216) | fast folders | folding 0.20, unfolding 0.48 (from its passage times) |
| ITO (arXiv 2305.18046) | four fast folders | 0.34 to 2.72, both directions |
| TITO (arXiv 2510.07589) | Timewarp tetrapeptides | unsigned discrepancy of the top ten timescales, median 0.43 |
| BioEmu2 (arXiv 2611.27924) | 78 test systems | autocorrelation at 100 ns; "sometimes relaxes too quickly"; slow kinetics "should be treated as qualitative hypotheses" |
| Dynbench (bioRxiv, Sep 2026) | proteins at 1 ns sampling | pass rates for MDGen and ConfRover; no ratio, no direction |

The ratios for PLaTITO and ITO were computed from the papers' tables in this check. The directions are mixed, which agrees with the second finding above.

Not found in any paper: a signed ratio with an MD-against-MD spread, for several emulators on common systems, with a classical Markov model built from the emulator's own training data at equal budget, on processes slow relative to the training trajectories. Closest on the baseline: MD-LLM-2 (arXiv 2610.10879) uses a Markov model from the same training trajectories, for passage probabilities up to 100 ps on alanine dipeptide only. Rates against experiment (NMR relaxation, temperature jump, single-molecule FRET, hydrogen exchange): nothing found. The position paper "Looking Under the Streetlight" (arXiv 2610.12518) asks for a benchmark with classical baselines and reference uncertainties and provides none.

**The kinetic-layer design is taken; the statistics of the layer are not.**

- ProtWorld: 12 state codes trained with a variational (VAMP-2) score across proteins, a next-code classifier trained by cross-entropy, a conditional generator. No reversibility, no lag consistency. Counts pooled over training proteins appear only as a baseline and lose to the classifier on next-code perplexity, a measure dominated by common transitions.
- MarS-FM: per-protein Markov models used only to draw training pairs, symmetrised as `(P + P^T) / 2` in the paper and the code; no state information at inference.
- Not found: a transferable layer with rates from a reversible matrix, a variational score or pooled counts; any prior, shrinkage, pooling across proteins or uncertainty for the layer of an emulator; pooling of counts or rates across proteins even as a standalone Markov-model method.
- For one system at a time the low-data tools exist: Bayesian reversible Markov models (Trendelkamp-Schroer et al. 2015), reweighting estimators (TRAM family), short-trajectory estimators (Strahan et al. 2023; Cheng and Weare 2024).

**The claim that could survive review:** in state-factorised emulators the slow-rate error sits in the transition model; replace the classifier with a reversible, lag-consistent transition model whose sparse per-system counts are shrunk toward a prior predicted across proteins, and show on unseen peptides that the slowest timescale comes within the MD-against-MD spread where the classifier does not, against long MD and against a per-system Markov model on the same data. Closest prior work to separate from: ProtWorld and Geng et al.; ancestors for single systems: Deep Generative MSMs and Mardt et al. 2020.

What cuts against it: pooling only helps if rates are predictable across systems, and with about 70 exits a per-system count already has about 12% noise; reversible estimators fail on ProtWorld's 450 K unfolding data, so the test bed must be equilibrium data (tetrapeptides, fast folders).

## Exp 18: are rates predictable across peptides? (done, 28 Dec 2026)

The question the surviving method rests on, tested on public tetrapeptide MD with no emulator: 400 training peptides, the 100 MDGen test peptides, 100 ns each. Units are single torsions with states shared across peptides; priors are pooled rates per residue type, with or without position and neighbour class. Design fixed on training peptides, test run once. Details and tables: `README.md`, Exp 18; code: `pep4/`.

- **Yes for side chains.** With no MD of the test peptide, the context prior gives a chi1 unit's slowest relaxation time with a median error of 0.17 to 0.18 (log units); 50 ns of the peptide's own MD gives 0.21, 10 ns gives 0.41. The 50 ns reference limits what can be resolved. The prior is worth about 40 to 70 independent events (chi1), nine times more than residue type alone.
- **Weakly for backbone flips, where MD has almost nothing.** A phi unit has a median of 2 transitions in 100 ns. The prior is worth 5 to 6 events and predicts held-out counts better than per-peptide counts at every budget up to 50 ns, but it does not rank peptides well.
- **The public test set does not determine its slowest rates.** For 59 of the 100 test peptides the slowest unit is a phi flip with a median of 2 transitions behind it; 65% of peptides have fewer than 10 transitions behind their slowest unit. Slow-timescale comparisons on these peptides (ProtWorld's 2.8 against 4.1 ns, the planned MDGen ratio) should be read with that in mind. Not yet checked through a TICA read-out.
- Not tested: coupled or collective coordinates; a learned next-state classifier on the same data; anything larger than a tetrapeptide.

## Exp 19: counted priors against learned classifiers (done, 28 Dec 2026)

Same peptides. Four predictors of a test peptide's transition probabilities: the two counted priors, a network on the same context, and a network on sequence and conformation (the kind of layer ProtWorld uses; tuned on held-out training peptides, five seeds). Details: `README.md`, Exp 19; code: `pep4/exp19_classifier.py`.

- **Same information, same answer.** A network given the context and the counted context prior agree on rates and relaxation times. Counting does not beat learning as such.
- **The structure classifier has the best cross-entropy and the worst rates.** Its expected event counts on unseen peptides are off by 5 to 11% on three side-chain torsions and by a factor of 1.6 on backbone flips, and its relaxation-time errors are higher on every side-chain torsion (0.22 against 0.18 on chi1). The loss it is trained on does not show this.
- **Anchoring the classifier to the counted prior is best on likelihood for all four side-chain torsions**, with the prior's rates. It fails on psi, where the counted prior is poor.
- This points to a layer in two parts: a pooled rate model for how often, a structure-conditional network for when, with the network constrained to the rate model's expected counts. Done here by rescaling after training; inside training it is untested, and it was not checked for novelty.

## Next steps

The first version of this note made one run decide the line: MDGen on 5 to 10 tetrapeptides, continue if mis-timed, drop if the ratios are consistent with 1. The literature check changed that (published numbers already show mis-timing in both directions), and Exp 18 passed the test that replaced it. Proposed next, none started and none yet agreed:

1. **Rollouts.** Exp 19 scores the layers along MD frames. The claim a paper needs is about timescales of generated trajectories: put the plain and the anchored layer in front of a conditional generator (or, as a first step, roll out the discrete layer alone with frames resampled from MD in the chosen state) and compare slow timescales with MD.
2. **Novelty check of the anchored layer** (rate-constrained classifier; statistical post-processing of forecasts; prior-shift correction in classification).
3. **Longer reference MD for a few test peptides** (cluster). A microsecond each for 10 to 20 test peptides would give the phi flips a reference and resolve the prior's error on side chains. Timewarp's tetrapeptide set has 1 microsecond test trajectories and may serve.
4. **From units to the peptide's slowest timescale.** Compose the unit rates into a joint model and compare with a TICA read-out on the full trajectory; check what the independence assumption costs.
5. **MDGen ratio on the cluster** (baseline row). `cluster/README.md` has corrected commands: the first version's download line fetched 1.4 TB and two commands failed. About 10 GPU-minutes for 10 peptides; run all 100 test peptides (23 GB). Not on the Mac: the patches needed there change the sampler. Given the finding above, restrict the conclusion to peptides whose slow process has enough transitions in MD.

The analysis script `cluster/kinetics_ratio.py` was corrected in the second session. The first version fitted its states on the same MD it scored, which reads a perfect emulator 6 to 17% too fast on synthetic data of the size of this test (`cluster/selftest_synthetic.py`). It now fits on one half of the MD, scores the other half and the generated trajectory at equal lengths, and returns 1.00 to 1.03, 0.48 to 0.50 and 1.96 to 2.12 where 1, 0.5 and 2 are expected. It also has a backbone-only read-out and treats symmetric side-chain flips as no transition.

MDGen generates 10 ns windows jointly, so a step-by-step model should be tested too before generalising. The MDGen steps have still not been run.

## Mistakes already made, so they are not repeated

- Baselines were handicapped in early versions (fewer training steps, fewer pairs). Give every method the same data and budget, and always include the classical all-pairs model.
- A reference timescale from a short trajectory was 20% off. Compute references from long runs and pass MD through every read-out used.
- Dropping rarely visited grid cells biased high-barrier read-outs. `its_rows` in `ala2/ala_common.py` only drops closed sets with under 1% of counts.
- Symmetrised count matrices are wrong with stratified (non-equilibrium) starts; use row-normalised ones.
- Flow models read slower with too few sampler steps; check the step count.
- Seed-to-seed noise of a slow timescale is 10 to 20% at these data sizes. Use five seeds and do not read meaning into smaller differences.
- Exp 17 did not save model weights, so read-outs could not be redone. Exp 17c saves them; do the same from now on.
- States fitted on the same trajectory that is scored make that trajectory read slower than an independent one, and a shorter trajectory reads slower than a longer one through the same states. Fit states on held-out data and compare equal lengths.
- Prior-work statements made from abstracts were wrong twice (ProtWorld's kinetics evaluation; a neural state assignment with a rate matrix). Read the evaluation section before writing "not done".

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
- Tetrapeptide torsions for Exp 18 (`pep4/data/`, 1.3 GB): `python fetch_torsions.py --split 4AA_train.csv --n 400 --seed 0`, then `--split 4AA_test.csv`. About three hours at 12 MB/s; 115 GB pass through, a quarter of a GB at a time.
- The conversation that produced this work. It is not stored anywhere a new session can read; this file and the README are the record.

## Running it

Python 3.13 was used with the versions in `requirements.txt`. OpenMM and openmmtools are only needed to re-check the force field (`python ala2/ff.py`); the simulator runs without them.

```
git clone https://github.com/adityasengar/random-stuff && cd random-stuff
git checkout claude/busy-davinci-ooabgw
cd protein-dynamics-exploration && pip install -r requirements.txt    # needs Python 3.13; e.g. uv venv --python 3.13 && uv pip install -r requirements.txt
python exp16_summary.py                 # toy high-barrier tables
cd ala2 && python exp17_summary.py      # alanine dipeptide tables
```
