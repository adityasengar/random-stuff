# Handoff: generative protein dynamics exploration

Status on 28 Dec 2026. Read this first; `README.md` has every experiment with tables and caveats.

Updated the same day from a second session on the laptop: a full-text literature check (section "Literature check" below), corrected MDGen instructions, a corrected analysis script, and Exp 18 to 21 (rates across tetrapeptides, sections below).

Updated on 29 Dec 2026: an audit of Exp 18 to 20 withdrew several claims (see "Mistakes" and the README sections), Exp 20 was rerun with corrected read-outs, and Exp 21 to 23 were added. The section "Where the ideas stand" is the current summary.

Updated on 30 Dec 2026 and 1 Jan 2027: MDGen was run and scored (Exp 24), and a second audit (written claims of Exp 20 to 24 against the result files and the cited papers) corrected the wording in several places; see "Mistakes". The code audit of the same day found that the "same model" row was a single draw and that a correct model reads about 1.1 at the peptide level, so every generator is too fast; Exp 25 to 27 were added (a trained per-residue generator, a coupling read-out, and the generator with a three-residue window).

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
- **With a kinetic layer the generator follows the layer exactly**, so the slow timing is the layer's (Exp 17). This holds on alanine dipeptide; ProtWorld's success in reaching a requested rare state drops from tetrapeptides to protein domains (47% to 15% by its judge, 32% to 4% structurally; its Table 3), so it is not general.
- **A learned layer is not good enough with about 70 observed exits** (1.15 to 1.41); early stopping on held-out data trades bias for noise (Exp 17b).
- **A counted layer matches the classical model** (1.01 to 1.06) and keeps it over 50 chained steps, with full structures (Exp 17c). It counts on torsions known to be the right coordinates, so this shows the generator does not spoil a correct kinetic model, nothing more.

## Where this leaves the method

The kinetic layer has no case as "a network that learns kinetics better". What remains is "Markov model plus conditional generator", which is close to Deep Generative MSMs, MarS-FM and ProtWorld. Novelty would have to come from how states and the layer are obtained on larger systems where no grid exists, and ideally across proteins.

After the literature check this narrows further. States shared across proteins exist (ProtWorld; Geng et al., arXiv 2606.14737). What was not found is the layer itself done properly: transition probabilities that are reversible and consistent across lags, estimated from few observed transitions with a prior pooled across proteins, with an uncertainty on the rate. ProtWorld's layer is a cross-entropy classifier, and its rollouts are about 30% too fast on tetrapeptides (the paper does not attribute this to the policy; it does attribute the late start on protein domains to the policy's miscalibrated stay probability, .45 predicted against .17 in MD).

## Literature check (28 Dec 2026)

Three reviews read the closest papers in full text (methods and evaluation sections). Search tools: web search, Lacuna, SciSpace, PubMed; no keyword search of bioRxiv or ChemRxiv, so "not found" is bounded.

**The benchmark gap is narrowed, not closed.** "Nobody has scored emulator kinetics against MD" is false. Published slow-timescale numbers:

| Paper | Systems | Emulator / MD |
|---|---|---|
| ProtWorld (arXiv 2612.18259) | 100 test tetrapeptides (the MDGen set) | slowest implied timescale 2.8 to 2.9 ns against 4.1 ns, about 0.7 |
| ProtWorld | protein domains at 450 K, folded start | too slow: leaves about 50 ns late |
| PLaTITO (arXiv 2602.11216) | one fast folder (A3D) | folding 0.20, unfolding 0.48 (from passage times in its text, against published MD values) |
| ITO (arXiv 2305.18046) | four fast folders | 0.34 to 2.72, both directions |
| TITO (arXiv 2510.07589) | Timewarp tetrapeptides | unsigned discrepancy of the top ten timescales, median 0.43 |
| BioEmu2 (arXiv 2611.27924) | 78 test systems | autocorrelation at 100 ns; "sometimes relaxes too quickly"; slow kinetics "should be treated as qualitative hypotheses" |
| Dynbench (bioRxiv, Sep 2026) | proteins at 1 ns sampling | pass rates for MDGen and ConfRover; no ratio, no direction |

The ratios for PLaTITO and ITO were computed from the papers' tables in this check. The directions are mixed, which agrees with the second finding above.

Not found in any paper: a signed ratio with an MD-against-MD spread, for several emulators on common systems, with a classical Markov model built from the emulator's own training data at equal budget, on processes slow relative to the training trajectories. Closest on the baseline: MD-LLM-2 (arXiv 2610.10879) uses a Markov model from the same training trajectories, for passage probabilities up to 100 ps on alanine dipeptide only. Rates against experiment (NMR relaxation, temperature jump, single-molecule FRET, hydrogen exchange): nothing found. The position paper "Looking Under the Streetlight" (arXiv 2610.12518) asks for a benchmark with classical baselines and reference uncertainties and provides none.

**The kinetic-layer design is taken; the statistics of the layer are not.**

- ProtWorld: 12 state codes trained with a variational (VAMP-2) score across proteins, a next-code classifier trained by cross-entropy, a conditional generator. No reversibility, no lag consistency. Counts pooled over training proteins appear only as a baseline and lose to the classifier on next-code perplexity, a measure dominated by common transitions.
- MarS-FM: per-protein Markov models used only to draw training pairs, symmetrised as `(P + P^T) / 2` in the paper and the code; no state information at inference.
- Not found: a transferable layer with rates from a reversible matrix, a variational score or pooled counts; any prior, shrinkage, pooling across proteins or uncertainty for the layer of an emulator; pooling of counts or rates across proteins as a predictive, evaluated model (correction, second check: pooled rotamer transition times per residue type exist as description, in the Dynameomics rotamer library, Scouras & Daggett 2011).
- For one system at a time the low-data tools exist: Bayesian reversible Markov models (Trendelkamp-Schroer et al. 2015), reweighting estimators (TRAM family), short-trajectory estimators (Strahan et al. 2023; Cheng and Weare 2024).

**The claim that could survive review:** in state-factorised emulators the slow-rate error sits in the transition model; replace the classifier with a reversible, lag-consistent transition model whose sparse per-system counts are shrunk toward a prior predicted across proteins, and show on unseen peptides that the slowest timescale comes within the MD-against-MD spread where the classifier does not, against long MD and against a per-system Markov model on the same data. Closest prior work to separate from: ProtWorld and Geng et al.; ancestors for single systems: Deep Generative MSMs and Mardt et al. 2020.

What cuts against it: pooling only helps if rates are predictable across systems, and with about 70 exits a per-system count already has about 12% noise; reversible estimators fail on ProtWorld's 450 K unfolding data, so the test bed must be equilibrium data (tetrapeptides, fast folders).

## Exp 18: are rates predictable across peptides? (done, 28 Dec 2026)

The question the surviving method rests on, tested on public tetrapeptide MD with no emulator: 400 training peptides, the 100 MDGen test peptides, 100 ns each. Units are single torsions with states shared across peptides; priors are pooled rates per residue type, with or without position and neighbour class. Design fixed on training peptides, test run once. Details and tables: `README.md`, Exp 18; code: `pep4/`.

- **Yes for side chains.** With no MD of the test peptide, the context prior gives a chi1 unit's slowest relaxation time with a median error of 0.18 (log units); 50 ns of the peptide's own MD gives 0.21, 10 ns gives 0.41 (on the rehearsal the prior and 50 ns tied, so: matches or beats 50 ns). The 50 ns reference limits what can be resolved. The prior is worth about 40 to 70 independent events for chi1; context adds a factor of 4 to 15 over residue type alone on chi1 to chi3 and nothing on chi4.
- **Weakly for backbone flips, where MD has almost nothing.** A phi unit has a median of 2 transitions in 100 ns. The prior is worth 5 to 6 events and predicts held-out counts better than per-peptide counts at every budget up to 50 ns, but it does not rank peptides well.
- **The public test set does not determine its slowest rates.** For 59 of the 100 test peptides the slowest unit is a phi flip with a median of 2 transitions behind it; 65% of peptides have fewer than 10 transitions behind their slowest unit. Slow-timescale comparisons on these peptides (ProtWorld's 2.8 against 4.1 ns, the MDGen ratio of Exp 24) should be read with that in mind. The slowest unit is picked from the peptide's own counts, which favours units with few events. A TICA read-out (Exp 20) resolves a slowest timescale for 67 of the 100 peptides, median 1.6 ns, and is noisy at this length; it excludes every peptide slower than 5 ns.
- Not tested: coupled or collective coordinates; a learned next-state classifier on the same data; anything larger than a tetrapeptide.

## Exp 19: counted priors against learned classifiers (done, 28 Dec 2026)

Same peptides. Four predictors of a test peptide's transition probabilities: the two counted priors, a network on the same context, and a network on sequence and conformation (the kind of layer ProtWorld uses; tuned on held-out training peptides, five seeds). Details: `README.md`, Exp 19; code: `pep4/exp19_classifier.py`.

- **Same information, about the same answer.** A network given the context and the counted context prior agree on totals and relaxation times; the counted prior has the lower deviance on side chains (1.96 against 2.38 on chi1), the network is better on psi and phi. Counting does not beat learning as such.
- **On side chains the structure classifier has the best cross-entropy and the worst rates.** Its expected event counts on unseen peptides are off by 5 to 11% on three side-chain torsions, and its relaxation-time errors are higher on every side-chain torsion (0.22 against 0.18 on chi1); its loss does not show this. On backbone flips it is off by a factor of 1.6, and there its cross-entropy is also worse than a context-only model's. This is one small network; without dropout the side-chain totals were within 2% and the flip error had the opposite sign.
- **Anchoring the classifier to the counted prior is best on likelihood for all four side-chain torsions**, with the prior's rates. It fails on psi, where the counted prior is poor.
- This points to a layer in two parts: a pooled rate model for how often, a structure-conditional network for when, with the network constrained to the rate model's expected counts. Done here by rescaling after training; inside training it is untested. Novelty: see the next section.

## Novelty check of the anchored layer (28 Dec 2026)

A second literature check (web search, Lacuna, SciSpace; bioRxiv and ChemRxiv not searchable by keyword, so "not found" is bounded). Verdict: the anchoring operation is known under several names and both halves have ancestors. No paper was found that combines them in an MD emulator.

| Part of the idea | Known as | Source |
|---|---|---|
| Rescaling after training | Multiplicative adjustment to a known class distribution (proved to lower log-loss when the target is exact; theirs renormalises all classes) | Kull & Flach 2015; Heiser, Allikivi & Kull, arXiv 2111.02529 |
| A close relative in climate models | Multiplicative constraint layer (downscaling); ACE2's moisture corrector (emulator). Both are per-step conservation constraints, not constraints on event rates | Harder et al., arXiv 2208.05424; ACE2, arXiv 2411.11268 |
| Event frequency in forecasts | Frequency-matching method | Zhu & Luo 2015 |
| Constraint inside training | Expectation regularisation; learning from label proportions | Mann & McCallum 2007; arXiv 1402.5902 |
| Rate constraint on a learned next-state model of MD | Path-sampled LSTM with a Maximum Caliber constraint on the mean number of transitions | Tsai, Fields, Xu, Kuo & Tiwary, arXiv 2203.00597 |
| Pooled rotamer rates per residue type | Dynameomics rotamer library (description, no prediction test) | Scouras & Daggett 2011 |
| Next-state model per torsion given the others | Dynamic graphical models (one system) | Olsson & Noé 2019 |

- **Closest prior work: Tsai et al. 2022.** A next-state LSTM on discretised MD is constrained so that its mean number of transitions equals a chosen value. Single-system models (shown on a 3-state toy, the Aib9 peptide and a quantum system), constraints set by hand (mean number of transitions, also an equilibrium constant), enforced by resampling paths and retraining; no structure conditioning, no unseen systems, no generator.
- **Not found:** the constraint target coming from a model pooled across systems; any kinetic calibration of ProtWorld, MarS-FM or MDGen (ProtWorld plots the calibration of its policy and does not correct it); the rate-constraint idea carried from climate emulators into molecular simulation; a pooled rate model with held-out evaluation, context regression, shrinkage and an uncertainty.
- **Defensible claim (narrowed after the audit of 29 Dec 2026):** for a small structure-conditional classifier, side-chain event totals on unseen peptides are off by 5 to 11% while its cross-entropy is the best, and backbone flips are off by 1.6 to 2 times; sign and size depend on regularisation. Constraining its expected counts to a separately estimated cross-system rate model fixes the side-chain rates and improves likelihood there; on flips it inherits the rate model's own 13% error, and on psi it does not help. ProtWorld already reports a miscalibrated stay probability for its policy and what it does to rollouts, without correcting it. A combination and a finding built from known operations. It needs rollout evidence to carry a methods paper.
- The psi failure of Exp 19 is consistent with the theory: the guarantee holds when the target rates are exact.
- Neighbours to add to the table: Raddi & Voelz (arXiv 2609.27236; a learned reversible transition matrix reweighted by Maximum Caliber to external targets, with a diffusion generator; single systems, populations not rates), independent Markov decomposition (Hempel et al. 2021; ancestor of treating every torsion as its own chain), and that Dynameomics also stratifies rotamer times by burial.

## Exp 20: the layers in closed loop (done 28 Dec 2026; audited and rerun 29 Dec 2026)

Each layer of Exp 19 drives a 100 ns trajectory in 50 ps steps on the 100 test peptides; a lookup of training-peptide frames stands in for the generator. Details: `README.md`, Exp 20; code: `pep4/exp20_rollout.py`. Numbers below are from the rerun with corrected read-outs; the README lists what the audit changed.

- **Anchoring holds in closed loop, with no MD of the peptide.** The plain classifier produces half the backbone flips MD shows (2.09, seeds 1.84 to 2.52) and is 6 to 8% off on side chains. Calibrated on its own generated frames toward the pooled rates, it is within 1% on side chains and 3% on flips (8% off on psi, as the pooled rates are). The side-chain part restates that the pooled rates were already calibrated (Exp 18).
- **Reproducing the 50 ps rates makes the rollout too fast, on psi and chi2 and at the peptide level.** Unit relaxation times at a 500 ps lag: 0.65 to 0.76 of MD on psi, 0.76 to 0.83 on chi2, 0.92 to 0.99 on chi1; a correct model reads 0.98 to 1.03. Chi3, chi4 and phi cannot be judged at that lag. Peptide timescale: 0.54 to 0.59 of MD, where a correct model reads 1.09 (1.01 to 1.13 over eight draws).
- **A pooled 500 ps target is a trade, not a fix.** It brings the 500 ps unit times to 0.96 to 1.05 on chi1 and chi2, costs 10 to 26% of the 50 ps transitions on side chains (half on psi), and moves the peptide timescale only to 0.66 to 0.67.
- The stand-in generator has no memory of the previous frame, so the gap at the peptide level cannot be assigned to the layer.
- Every table now has a "same model" row: one replica of a rollout scored against the others. It is the value a correct model gets and the noise floor of the read-out.

## Exp 21: where the memory comes from (done, 29 Dec 2026)

MD only, 150 training peptides, equal lengths. Details: `README.md`, Exp 21; code: `pep4/exp21_memory.py`.

- **A chain with a unit's own 50 ps rates relaxes too fast at a 500 ps lag:** 0.47 of MD for psi, 0.73 for chi2, 0.90 for chi1. Chi3, chi4 and phi cannot be judged at that lag.
- **Core-set states recover a tenth to a third of the gap** on psi and chi2, depending on the core width, and nothing on chi1. The planned core-set repeat of Exp 18 to 20 was therefore not run.
- **Conditioning on the rest of the residue recovers about as much.** Neither explains the memory alone.
- Two earlier statements were wrong and are corrected in the README: that re-crossings are the cause (Exp 20, first write-up), and that most of the memory is in the other torsions (Exp 21, first version, which did not compare equal lengths).

## Exp 22 and 23: memory in the layer, memory in the generator (done, 29 Dec 2026)

Both scored once on the 100 peptides of the MDGen validation split (`pep4/4AA_val.csv`), which nothing here had used before; Exp 20 was scored on them too and its findings held. Details: `README.md`, Exp 22 and 23; code: `pep4/exp22_history.py`, `pep4/exp23_analog.py`.

- **Exp 22, a layer that sees its own state history.** No gain in one-step cross-entropy. In rollouts, with anchoring, unit relaxation times at 500 ps recover half to two thirds of the gap (chi2 0.74 to 0.86, a correct model 0.99; chi1 0.87 to 0.94, a correct model 0.98). The peptide timescale is not shown to move (0.68 to 0.73).
- **Exp 23, a generator that sees the previous frame.** "Analog" generator: the next torsions of a residue are copied from one of the 10 stored training pairs (frame, frame 50 ps later) of the same residue type and position whose first frame is nearest to the current one. Nothing is trained.
  - Same layer, same rates, analog instead of memoryless generator: peptide timescale 0.63 to 0.80 of MD.
  - **No layer at all: 1.01 of MD** on the fresh peptides and 0.92 on the 100 test peptides, where a correct model reads 1.11 and 1.09 (eight draws; the single draws first quoted were 0.98 and 1.13): 0.91 and 0.84 of the correct-model value, so 10 to 20% too fast, against 0.50 to 0.57 for the memoryless layers. Unit relaxation times at 500 ps inside the correct-model range. Side-chain totals within 2% on both sets; psi 1.02 and backbone flips 1.12 on the fresh peptides, psi 1.13 to 1.16 and flips 0.97 to 0.99 on the test peptides.
  - With a 50 ps layer on top the rollout is faster on both sets (peptide ratio 0.80 to 0.87 against 1.01; 0.74 to 0.79 against 0.92). On chi2 the loss is clear on the fresh peptides (0.71 to 0.76 against 0.89) and smaller on the test peptides. The cause was not isolated.
  - Its per-peptide error (0.39) cannot be told apart from the anchored classifier's with the same generator (0.34); a correct model reads 0.28 to 0.29. Its per-unit rates are less accurate than the context prior's.
  - Rehearsal only (40 held-out training peptides): the anchored history layer of Exp 22 with the analog generator reads 0.89 against 0.83 for no layer and 0.80 for the layer without history. Thirty peptides: the three are not separated. Not run on fresh peptides.
- **Anchoring confirmed on fresh peptides:** plain classifier 2.0 to 2.8 on flips and 4 to 9% off on side chains; anchored 1.08 and within 1%.

## Exp 24: MDGen next to the analog generator (done, 30 Dec 2026)

MDGen's published model, one 100 ns trajectory for each of its 100 test peptides, run on the laptop CPU with the sampler unchanged; scored with the analog generator through one tool. Details: `README.md`, Exp 24; results in `pep4/exp24_runs/`; the generated trajectories are in `mdgen_work/` next to the repository, not in git.

- **Peptide timescale: no difference between the two, and both too fast.** MDGen 0.83 of MD (95% 0.68 to 0.98), analog 0.80 and 0.94 in two replicas, per-peptide error 0.39 against 0.35 and 0.41. A correct model reads 1.06 (0.96 to 1.12 over eight draws), so both are probably 10 to 25% too fast. 60 to 70% of the variance of a per-peptide log ratio is shared between two sources, as expected if the 50 ns MD reference dominates.
- **Side chains: MDGen's chi1 is about 15% too fast** (0.86, 0.82 to 0.87; a correct model 1.00 with a spread of 0.02). It survived every check of the audit and is the firmest result of the comparison. Chi2 is 7% too fast at 50 ps. The analog generator is within the noise at 50 ps and borderline at 500 ps (0.94 to 0.95).
- **Backbone flips: MDGen's deficit is resolved only at a 500 ps lag** (1.34, 1.09 to 1.67); at 50 ps it is not (1.15, 0.95 to 1.40). Psi transitions: MDGen 19% too few (two spreads), the analog generator 13 to 14% (not resolved).
- So a generator with nothing trained, on 400 of 3,109 training peptides, cannot be told apart from MDGen at the peptide level with one MDGen run, and is closer on side chains and backbone flips (psi is off for both), in torsion space, on tetrapeptides. The comparison is not symmetric: MDGen is all-atom, trained at 10 ps and used as published; the analog generator copies real frames, draws residues independently and yields torsions only (README, Exp 24).

## Exp 25 and 26: a trained per-residue generator; distributions and coupling (1 Jan 2027)

Details: `README.md`, Exp 25 and Exp 26; results in `pep4/exp25_runs/` and `pep4/exp26_runs/`.

- **Exp 25: retrieval is not the ingredient.** A network of 0.6 million weights, trained for five minutes on the pairs the analog generator copies from (next torsions of a residue given its current torsions, type and position), reads the same at the peptide level: 0.96 to 0.98 on the validation peptides (analog 1.01, correct model 1.11) and 0.86 on the test peptides (analog 0.92, correct model 1.09). It is 3 to 7% faster than the analog generator on side-chain unit times. What matters is that the generator gets the residue's previous torsions as continuous values and no discrete 50 ps layer sits in between.
- **Exp 26: coupling between residues is where MDGen is ahead.** Mutual information between torsions of different residues, above a time-shifted control: MDGen has 0.65 of MD's (0.55 to 0.76), the analog generator none, by construction. The coupling is small in tetrapeptides (0.003 nats per pair; 0.02 for the most coupled twentieth), which is why the timescale read-outs did not see it. Torsion distributions are about equally good for both.
- **Exp 27: a three-residue window gives the coupling.** The Exp 25 network, also given the torsions of the residues next to it and drawn in order along the chain, reproduces 0.67 of MD's coupling (MDGen 0.63), has backbone distributions closer to MD than MDGen's, and reads about 0.9 of a correct model at the peptide level in the rollout read-out (0.98 to 1.01 against a correct-model 1.09; 0.86 without neighbours). In single trajectories the peptide timescale is not resolved between any two generators. Its chi1 stays 6 to 12% fast at 500 ps (MDGen 16%).
- Read together: on tetrapeptides, in torsion space, a 0.6-million-weight local network trained in minutes is level with or closer to MD than MDGen on every read-out used here. Either tetrapeptides are too easy a benchmark for kinetics, or a local model in internal coordinates is the right inductive bias; longer chains decide between the two.

## Novelty check of the analog generator (29 Dec 2026)

One subagent, about 110 searches and page reads; its verification level per paper is in brackets. A forward-citation pass on the data-driven Langevin papers was not done and is the likeliest place for a missed precedent.

- **The algorithm is published.** "Draw one of the K nearest stored states uniformly, advance it by its recorded evolution, repeat" is the analog Markov chain of climate science: Miloshevich, Lucente, Yiou & Bouchet 2024 (arXiv 2307.09060), who draw uniformly and settle on 10 neighbours, after Yiou 2014 (Geosci. Model Dev. 7, 531), who draws among 20 analogues with weights [both read directly]. Statistical ancestor: the nearest-neighbour bootstrap of Lall & Sharma 1996.
- **Nearest-neighbour propagation of MD data is published.** The data-driven Langevin equation of the Stock group (Hegger & Stock 2009; Lickert, Wolf & Stock 2021, arXiv 2105.04344) estimates drift and noise from the k nearest neighbours in MD data and propagates with fresh noise. Always the molecule the data came from, in about five collective coordinates; it needed its friction rescaled to get slow timescales right when the step was shorter than the memory time [2021 paper in full text, the rest abstracts].
- **Closest in MD otherwise:** "synthetic MD" from a fine Markov model with one stored structure per state (Russo & Zuckerman, arXiv 2204.04343; per system); residue-centred kinetic basis sets (Vitalini, Noé & Keller 2015); local residue statistics for one peptide (Rudzinski & Bereau); fragment libraries copied into a different molecule for static ensembles (hierarchical chain growth, Pietrek, Stelzl & Hummer 2020).
- **Not found:** a per-residue analog sampler transferred across molecules by residue type and position; any nearest-neighbour, analog or copy-the-training-data baseline in the MD emulator papers opened (MDGen, Timewarp, TITO, MarS-FM, GLDP); any trained MD emulator conditioned on retrieved transition pairs. The position paper "Looking Under the Streetlight" (Olsson, Noé, Rotskoff & Lindorff-Larsen, arXiv 2610.12518) names weak classical baselines as a recurring flaw and does not propose this one.
- **Outside MD the two framings are anticipated.** As a baseline: copying what followed the best match beats time-series foundation models on chaotic systems ("context parroting", Zhang & Gilpin, arXiv 2505.11349), and model-analogs are a standard skill baseline in seasonal forecasting (Ding et al. 2018). As a method: RAP (Jia et al., arXiv 2510.24049) feeds the retrieved analog's future to a neural predictor and reports that the hybrid beats analog-only [abstract].
- **Unsafe claims:** first nonparametric or training-free MD emulator; a new algorithm; first transfer of local dynamics across molecules; "nonparametric beats learned emulators" in general (the comparison here is with one discrete-state model and a memoryless generator, and elsewhere trained models win with enough data); "without bias" without stating the lag and the peptide set.
- **Defensible:** to our knowledge the analog Markov chain has not been used across molecules as an MD emulator or as a baseline for one. That is a baseline-and-finding claim, not a method claim. A retrieval-conditioned trained generator would be a known recipe moved to MD, and would need the analog-only ablation.

## Where the ideas stand (1 Jan 2027)

- **A. Rate anchoring** (Exp 18 to 20, confirmed on fresh peptides). It fixes event totals of a structure-conditional classifier and nothing else. A component and a finding; the operation is known (novelty check above).
- **B. Memory in a discrete layer** (Exp 21, 22). A history layer recovers half to two thirds of the unit-level memory and the loss does not show it. With generators that see the previous frame no discrete layer is needed, and adding one made rollouts faster. Set aside unless a discrete layer comes back for another reason.
- **D. Local generators in torsion space** (Exp 23 to 27). Three forms, none new as an algorithm: stored pairs (the analog Markov chain of climate science), a per-residue network, and the same network with a three-residue window. At the peptide level they read 0.8 to 0.9 of a correct model where memoryless layers read 0.5 and MDGen 0.8; the windowed one also has MDGen's coupling. Two uses:
  - **as baselines with floors**: the comparison every trained emulator should be put through, next to the eight-draw value a correct model reads. No such baseline, and no independent signed kinetics measurement of MDGen, was found in the literature (audit). This is a benchmark-and-finding paper as it stands.
  - **as a method**: a local stencil in internal coordinates, as in weather models, which transfers to any chain length by construction. Not yet a method claim: it has only been shown where the window covers most of the molecule.
- **C. Constraint on long-run statistics** (Exp 20 long-lag target): one scalar per unit trades 50 ps transitions for 500 ps ones. Set aside.

## Next steps

1. **Longer chains.** The test that separates "tetrapeptides are easy" from "local models are right": train the windowed network on tetrapeptides and roll it out on longer peptides with public MD, against that MD and against an emulator trained for them. Needs a dataset with peptides of more than four residues and enough length per trajectory; not yet looked for.
2. **More reference MD.** Every peptide-level comparison is limited by the 50 ns halves of the reference (a correct model has an error of 0.3 per peptide). Job 2 (1 microsecond for 17 test peptides) addresses it; not run.
3. **A second MDGen run** is in progress on the laptop (`REP=rep1 SEED0=1000`), for MDGen's own run-to-run spread.
4. **Structures.** The local generators give torsions; a comparison on all-atom read-outs needs coordinates rebuilt from torsions with fixed bond geometry, and a check for clashes.
5. **A fresh peptide set.** The validation and test splits have both been read several times. The 2,709 training peptides not downloaded here are untouched, and valid for everything except MDGen, which trained on them.
6. Cluster jobs 1 and 3 (`cluster/`), unchanged and not run.

## Mistakes already made, so they are not repeated

- Baselines were handicapped in early versions (fewer training steps, fewer pairs). Give every method the same data and budget, and always include the classical all-pairs model.
- A reference timescale from a short trajectory was 20% off. Compute references from long runs and pass MD through every read-out used.
- Dropping rarely visited grid cells biased high-barrier read-outs. `its_rows` in `ala2/ala_common.py` only drops closed sets with under 1% of counts.
- Symmetrised count matrices are wrong with stratified (non-equilibrium) starts; use row-normalised ones.
- Flow models read slower with too few sampler steps; check the step count.
- Seed-to-seed noise of a slow timescale is 10 to 20% at these data sizes. Use five seeds and do not read meaning into smaller differences. (Exp 22 and 23 used three classifier seeds and one rollout seed for the context prior and the free generator; Exp 24 has one MDGen run.)
- Exp 17 did not save model weights, so read-outs could not be redone. Exp 17c saves them; do the same from now on.
- States fitted on the same trajectory that is scored make that trajectory read slower than an independent one, and a shorter trajectory reads slower than a longer one through the same states. Fit states on held-out data and compare equal lengths.
- Prior-work statements made from abstracts were wrong twice (ProtWorld's kinetics evaluation; a neural state assignment with a rate matrix). Read the evaluation section before writing "not done".
- **A read-out compared unequal lengths again.** Exp 20 read unit relaxation times at a 500 ps lag from rollouts pooled over 16 x 100 ns against a 50 ns MD reference. Near the resolution of the lag a shorter trajectory reads longer, so a model that is exactly right read 0.7 to 0.8 on fast torsions. The audit of 29 Dec 2026 found it; the read-out now works in 50 ns pieces and prints a "same model" row (one replica of a rollout scored against the others), which is the value a correct model gets. Every read-out needs that row.
- **A pseudo-count leaked into a headline ratio.** Half a count per cell, added to keep a deviance finite, was also used in the event totals, and for the MD row it produced a "noise level" of 0.73 where the truth was 1.00.
- **The test peptides have been reused** by Exp 18, 19 and 20, each designed after reading the previous test tables, and again by Exp 23 and 24. A fresh set is needed before any number is called a test result in a paper. The validation split of the MDGen data has since been used by Exp 20, 22 and 23; the 2,709 training peptides not downloaded here are what is left untouched.
- **Summaries drifted above the tables.** The second audit (1 Jan 2027) found every table right and four summary sentences too strong: "reads 0.9 to 1.0" for a generator measured at 0.78 to 1.01, "unbiased" on the strength of one peptide set, "most of the gap" for half of it, and a transition count on psi and flips quoted from the set where it looked best. Quote a result with the value a correct model reads next to it, and from every set it was measured on.
- **A file format carried a convention twice.** Symmetric side-chain angles are doubled when a torsion file is read; the analog trajectories were saved from memory, already doubled, and were doubled again on reading. Caught on 1 Jan 2027 while writing Exp 26; it moved the analog rows of Exp 24 by 0.01 to 0.02. A trajectory written to disk should be read back and compared with its source once.
- **The floor was one draw.** The "same model" row used a single replica as the stand-in for MD. On the validation peptides that draw was the lowest of eight (0.98 against a mean of 1.11), and "no bias" for the analog generator rested on it. The second audit found it; the rollout code now prints the eight-draw distribution. A noise floor is a distribution: report its mean and spread, never one sample.
- **A cause was stated without a test.** The first write-up of Exp 20 put the memory at a 50 ps step down to re-crossings of state boundaries. Exp 21 tested it and it accounts for at most a third. An explanation of a result is a claim and needs its own check before it is written as fact.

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
- Tetrapeptide torsions for Exp 18 (`pep4/data/`, 1.3 GB): `python fetch_torsions.py --split 4AA_train.csv --n 400 --seed 0`, then `--split 4AA_test.csv`. About three hours at 12 MB/s; 115 GB pass through, a quarter of a GB at a time. For Exp 20, 22 and 23 on fresh peptides also `--split 4AA_val.csv` (about 40 minutes).
- The conversation that produced this work. It is not stored anywhere a new session can read; this file and the README are the record.

## Running it

Python 3.13 was used with the versions in `requirements.txt`. OpenMM and openmmtools are only needed to re-check the force field (`python ala2/ff.py`); the simulator runs without them.

```
git clone https://github.com/adityasengar/random-stuff && cd random-stuff
git checkout claude/busy-davinci-ooabgw
cd protein-dynamics-exploration && pip install -r requirements.txt    # needs Python 3.13; e.g. uv venv --python 3.13 && uv pip install -r requirements.txt
python exp16_summary.py                 # toy high-barrier tables
cd ala2 && python exp17_summary.py      # alanine dipeptide tables
cd ../pep4                              # tetrapeptides, after fetching the torsions (see above); run in this order
python exp18_pooling.py && python exp19_classifier.py
python exp20_rollout.py --eval_split 4AA_val.csv     # rollouts of the layers; also trains and stores the classifiers
python exp21_memory.py
python exp22_history.py --eval_split 4AA_val.csv     # layer with history
python exp23_analog.py --eval_split 4AA_val.csv --seeds 3     # analog generator
python exp25_trained.py --eval_split 4AA_val.csv     # Exp 25: trained per-residue generator (default split: test; --dev for the rehearsal)
python exp25_trained.py --neigh chain --save WORK/trained_test/chain     # Exp 27: with neighbours; saves two trajectories for the tools below
# Exp 24 and 26 need MDGen's trajectories (cluster/README.md, "Running it on a Mac") and saved analog trajectories:
python exp23_analog.py --save WORK/analog_test --save_reps 2
python exp20_external.py --gen WORK/torsions_mdgen_rep0 --gen_dt_ps 10 --out exp24_runs/mdgen_rep0.json     # one trajectory per peptide against MD
python exp24_intervals.py exp24_runs/mdgen_rep0.json exp24_runs/analog_rep0.json exp24_runs/analog_rep1.json
python exp26_coupling.py --gen MDGen=WORK/torsions_mdgen_rep0:10 analog=WORK/analog_test/rep0:50     # distributions and coupling
```
