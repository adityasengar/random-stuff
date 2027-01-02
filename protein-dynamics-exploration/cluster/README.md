# Cluster test 1: does an existing emulator get relaxation times right?

The toy and alanine dipeptide experiments left one robust finding: a generative emulator mis-times
slow transitions, in a direction that is not consistent (too fast in the toy, too slow on alanine
dipeptide). This test asks the same question of a published emulator on real peptides. The generation step
is written for a GPU; it also runs on a laptop CPU in about 17 hours (section "Running it on a
Mac"), and the analysis runs on CPU.

Emulator: MDGen (Jing et al. 2024), forward-simulation model for tetrapeptides. It generates 10 ns
at a time (1000 frames, 10 ps apart) and chains rollouts.

**Status.** Run on a laptop CPU on 29 and 30 Dec 2026 for the 100 test peptides (README, Exp 24); the
cluster job has not been run. On 28 Dec 2026 the steps below were checked against the MDGen repository
(master `81482a403b`) and the Hugging Face file listings, without downloading or running anything.
The first version of this file had three commands that fail; they are corrected here. The package
versions are a choice based on MDGen issue #1 and have not been tried.

## Steps (cluster)

```
git clone https://github.com/bjing2016/mdgen && cd mdgen && git checkout 81482a403b
python3.12 -m venv .venv && . .venv/bin/activate
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install pytorch_lightning==2.4.0 "numpy<2" pandas scipy mdtraj biopython wandb dm-tree einops torchdiffeq fair-esm tqdm scikit-learn huggingface_hub

# two fixes MDGen needs: an undefined argument in the prep script, and indexing under current numpy/torch (MDGen issue #1)
sed -i 's/args\.atlas_dir/args.sim_dir/g' scripts/prep_sims.py
sed -i 's/return data\[ranges\]/return data[tuple(ranges)]/' mdgen/tensor_utils.py

NAMES="FLRH IMRY RTVD PIDV AKIR IPGD HTIQ WWQW KDFM ESSS"        # first 10 rows of splits/4AA_test.csv
( echo name,seqres; for n in $NAMES; do echo $n,$n; done ) > splits/pilot10.csv
INC=(); for n in $NAMES; do INC+=("4AA_sims/$n/$n.xtc" "4AA_sims/$n/$n.pdb"); done
hf download bjing-mit/tetrapeptide-sims --repo-type dataset --local-dir data --include "${INC[@]}"   # about 2.3 GB
hf download bjing-mit/mdgen forward_sim.ckpt --local-dir .                                           # 137 MB

python -m scripts.prep_sims --split splits/pilot10.csv --sim_dir data/4AA_sims --outdir data/4AA_data --num_workers 10 --suffix _i100 --stride 100

# smoke test: one peptide, one 10 ns window; prints the sampling time
python sim_inference.py --sim_ckpt forward_sim.ckpt --data_dir data/4AA_data --suffix _i100 --split splits/pilot10.csv --pdb_id FLRH --num_rollouts 1 --num_frames 1000 --xtc --out_dir out/smoke

# the run: 100 ns per peptide. MDGen sets no random seed, so repeat into rep1, rep2, ... for the emulator-against-emulator spread
python sim_inference.py --sim_ckpt forward_sim.ckpt --data_dir data/4AA_data --suffix _i100 --split splits/pilot10.csv --num_rollouts 10 --num_frames 1000 --xtc --out_dir out/rep0

pip install mdtraj scikit-learn
python /path/to/kinetics_ratio.py --md_dir data/4AA_sims --gen_dir out/rep0 --out mdgen_kinetics_rep0.csv
python /path/to/kinetics_ratio.py --md_dir data/4AA_sims --gen_dir out/rep0 --out mdgen_kinetics_rep0_bb.csv --features backbone
```

What differs from the first version of this file, and why:

- **Download.** Without `--include` the dataset line fetches the whole repository, 1.40 TB (754 GB of
  explicit-solvent runs plus an implicit-solvent set that is not needed). One peptide folder is about
  0.23 GB; all 100 test peptides are 22.9 GB.
- **`--split`, not `--splits`.** MDGen's own README has the same typo.
- **`prep_sims.py` crashes** on `args.atlas_dir`, which is never defined. Prepping with `splits/4AA.csv`
  would also need all 3,309 peptides and stops at one training peptide (`AHKR`) with an empty file,
  so use the test split or a pilot split.
- **Subset runs** need their own split file (or `--pdb_id`): `sim_inference.py` stops at the first
  peptide in the split that has no prepared data.
- **`--xtc` is required.** Without it no `.xtc` is written and the analysis skips every peptide.
- **`--num_rollouts` defaults to 100**, so pass 10.
- The pinned `torch==1.12.1+cu113` of MDGen's README needs Python 3.10 or older and may not support
  current GPUs; check the card type if you prefer the original environment.

Cost: the MDGen paper gives about 60 GPU-seconds per 100 ns on an A6000, so 10 peptides are about
10 minutes of sampling and all 100 test peptides an estimated 2 to 4 hours on one GPU including file
writing. The 5 to 10 peptide limit of the first version was a laptop constraint; on a cluster run
all 100, because about a quarter are expected to be unresolved (the paper reports the slowest
coordinate decorrelating within 10 ns for 74 of 100).

The file layout (`data/4AA_sims/NAME/NAME.xtc`), the 0.1 ps MD frame spacing, the 10 ps generated
spacing and the 10 ns windows were confirmed, so the analysis defaults are right. Keep
`--block_ps 10000` equal to the rollout length: the first frame of each window regenerates the
last frame of the previous one, and counting across the boundary would add near-zero-time pairs.

## What the script reports

For each peptide: the slowest and second relaxation time of MD and of the generated trajectory,
read through the same states, the same lag (100 ps) and the same estimator, and their ratio. A
ratio below 1 means the emulator relaxes too fast.

- **Held-out states.** TICA and the states are fitted on the first half of the MD trajectory. The
  second half of MD and the generated trajectory are scored, so both are out of sample (`--fit first`,
  the default; `--fit second` swaps the halves; `--fit all` is the first version's behaviour).
- **Equal lengths.** The generated trajectory (100 ns) is cut into pieces as long as the scored MD
  (50 ns) and the timescales of the pieces are averaged, because a shorter trajectory reads slower
  through the same states. Keep the MD stride at 100 for the same reason: the two sides should have
  the same frame spacing.
- `ratio_t1`, with a block-bootstrap interval per peptide.
- `null_ratio_t1`: two equal parts of the scored MD against each other. This is what the ratio looks
  like when nothing is wrong. Each part is about 20 ns, so its spread overstates the noise of the
  main ratio.
- `insample_ratio_t1`: the MD half the states were fitted on against the scored half. Above 1 is the
  in-sample inflation the hold-out removes.
- `ratio_acf`: the same question without a Markov model (decay time of the slowest TICA coordinate).
- `resolved`: the MD timescale is more than 3 lags and less than a tenth of the scored MD. With
  50 ns scored per peptide that means below 5 ns.
- `tic0_feature`: the torsion the slowest coordinate follows most closely.
- `--features`: `sym` (default) uses all torsions, with Phe/Tyr chi2, Asp chi2 and Glu chi3 at
  doubled angle so that a ring or carboxylate flip, which only swaps two equivalent atom labels, is
  not counted as a transition. `backbone` uses phi and psi only. `all` is the first version's plain
  torsions.

The summary gives the median ratio over peptides with an interval, and the share below 1.

## Self-tests

**Synthetic torsions** (`selftest_synthetic.py`, no files needed). 100 systems of 22 torsions (44
features) with known kinetics, 100 ns of "MD" and 100 ns "generated", an independent trajectory at
the same speed, double speed or half speed. Median ratio over the systems, with the 95% interval of
the median:

| Slowest relaxation | True ratio | Held-out states, equal lengths (now) | States fitted on the scored MD (first version) |
|---|---|---|---|
| 800 ps | 1.0 | 1.00 (0.93 to 1.05) | 0.92 (0.87 to 0.98) |
| 800 ps | 0.5 | 0.49 (0.47 to 0.51) | 0.47 (0.45 to 0.49) |
| 800 ps | 2.0 | 2.12 (2.03 to 2.30) | 1.90 (1.82 to 2.08) |
| 2000 ps | 1.0 | 1.02 (0.93 to 1.08) | 0.94 (0.86 to 0.98) |
| 2000 ps | 0.5 | 0.50 (0.46 to 0.52) | 0.45 (0.43 to 0.48) |
| 2000 ps | 2.0 | 2.10 (1.92 to 2.39) | 1.88 (1.74 to 2.11) |
| 5000 ps | 1.0 | 1.03 (0.92 to 1.23) | 0.83 (0.76 to 0.99) |
| 5000 ps | 0.5 | 0.48 (0.43 to 0.54) | 0.37 (0.34 to 0.41) |
| 5000 ps | 2.0 | 1.96 (1.62 to 2.18) | 1.77 (1.61 to 2.05) |

- The first version read a perfect emulator 6 to 17% too fast, more for slower processes. That is
  the size of effect the test is looking for, so results from `--fit all` should not be used.
- Fitting on held-out MD alone was not enough: scoring 50 ns of MD against 100 ns of generated data
  still read 0.90 to 0.96. Equal lengths removed that.
- Fitted half against scored half reads 1.14, 1.29 and 2.11 at the three timescales: with half the
  trajectory to fit on, in-sample MD looks much slower than it is.
- The MD-against-MD null has a median of 0.92 to 1.02 and a wide spread per system.
- The synthetic torsions are independent two-well hops, simpler than a peptide.

**Alanine dipeptide** (`make_test_systems.py`): the first version of the script returned 0.98 (0.93
to 1.04), 0.47 (0.45 to 0.50) and 1.96 (1.86 to 2.07) for independent MD, double speed and half
speed on 205 ns per side. Four features and many relaxation times, so the in-sample effect is small
there. Not rerun with the current script (the alanine dipeptide data are not on this machine).

## Checks to run with the measurement

- **Backbone only** (`--features backbone`), and look at `tic0_feature`: if the slowest coordinate
  is a side-chain torsion, the ratio is about that side chain.
- **Replicates.** Three to five generations per peptide into separate folders; their spread is the
  emulator-against-emulator noise.
- **Solver tolerance.** MDGen samples with an adaptive solver at relative tolerance 1e-3
  (`mdgen/wrapper.py`, the `sample_ode` call). Flow models read slower with a coarse sampler
  (Exp 13), so rerun two peptides with a tighter tolerance.
- **Weights.** MDGen's inference script does not load averaged (EMA) weights (MDGen issue #4). That
  is the published pipeline; leave it, and print `model.args` once to record it.
- **Both halves.** Rerun with `--fit second`; the two answers should agree within the bootstrap interval.

## What is already published on these peptides

- MDGen's own paper reports per-torsion relaxation times against MD ("excellent agreement for
  sidechain torsions and reasonable agreement for backbones") and no implied timescale.
- ProtWorld (arXiv 2612.18259, App. D) reports for its own model on the same 100 test peptides a
  slowest implied timescale of 2.8 to 2.9 ns against 4.1 ns in MD, about 30% too fast.
- Dynbench (bioRxiv, Sep 2026) scores MDGen on temporal statistics of proteins at 1 ns sampling as
  pass rates, without a ratio or direction.

So the MDGen ratio is a baseline row beside those numbers, not a first measurement. See `HANDOFF.md`.

## What decides the next step

- Median ratio on resolved peptides clearly outside the MD-against-MD spread, in the backbone-only
  read-out too: the published emulator mis-times slow processes, and a kinetic layer has a target.
- Ratio consistent with 1: MDGen's joint 10 ns windows get within-window kinetics right. That is its
  most favourable regime (nothing slower than a window is tested), so it does not clear step-by-step
  emulators; ProtWorld's own number above says they do mis-time.

## Running it on a Mac

**On the CPU it works, with the published sampler unchanged** (checked 29 Dec 2026 on an M4 Pro): about 2 minutes per 10 ns window, so about 20 minutes per peptide for 100 ns, two peptides at a time. The edits to MDGen are the device (`cpu` instead of `cuda`, `map_location` when loading the checkpoint), an optional seed, skipping finished peptides, and the two fixes above.

```
WORK=/path/to/mdgen_work bash mdgen_local_cpu.sh setup
WORK=/path/to/mdgen_work OMP_NUM_THREADS=5 bash mdgen_local_cpu.sh run 0 2 &     # two workers over mdgen_local_order.txt
WORK=/path/to/mdgen_work OMP_NUM_THREADS=5 bash mdgen_local_cpu.sh run 1 2 &
WORK=/path/to/mdgen_work PY=/path/to/python bash score_mdgen_local.sh            # any time: scores what is finished, next to the analog generator
```

`mdgen_local_order.txt` is the 100 test peptides in a fixed random order, so the finished ones are a random sample at any time. The analog trajectories it is compared with come from `python pep4/exp23_analog.py --save $WORK/analog_test`.

**On Apple's GPU it is not recommended:** the adaptive solver would have to run in single precision, because the Apple GPU has no 64-bit floats, and that changes the sampler from the published pipeline. An earlier version of this section gave that as a reason against the Mac altogether; it only applies to the GPU.

## Jobs (written 29 Dec 2026, none run)

Three job scripts, each with SLURM headers and also runnable with `bash`. Set the partition and account for the cluster, `REPO` to this repository's `protein-dynamics-exploration` folder and `WORK` to a scratch directory. None has been executed: the commands were checked against the MDGen repository and the Hugging Face listings only, and the run times are estimates.

| Script | What it does | Estimated cost |
|---|---|---|
| `job1_mdgen_baseline.sbatch` | The steps above for all 100 test peptides, three independent generations, then the peptide-level ratio (`kinetics_ratio.py`) and the per-torsion read-outs of Exp 20 (`pep4/exp20_external.py`) | 2 to 4 GPU-hours per generation, 30 GB of disk |
| `job2_long_md.sbatch` | 1 microsecond of MD for 17 test peptides (every sixth in alphabetical order) with MDGen's own simulation script, started from the public structures; torsions saved every 1 ps | About one GPU-day per peptide (not measured) |
| `job3_all_training_peptides.sbatch` | Exp 18 to 20 on all 3,109 training peptides; results go to `pep4/exp18_runs_all` and so on | 720 GB of download passing through, 10 GB kept; a few hours of compute |

`pep4/exp20_external.py` was checked on MD replayed as if it were generated: the MD itself gives 1.00 on every per-torsion read-out (the peptide-level read-out is not a valid check in that case: it reads 1.24, because one of the two replayed pieces is the half the states were fitted on; audit of 1 Jan 2027), and MD played at double speed gives relaxation times of 0.50 to 0.56 of the reference on chi1 to chi3 at a 50 ps lag.
