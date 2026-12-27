# Cluster test 1: does an existing emulator get relaxation times right?

The toy experiments left one robust finding: an emulator trained on single short steps relaxes too
fast when rolled out. This test asks the same question of a published emulator on real peptides.
It needs a GPU for the generation step; the analysis runs on CPU.

Emulator: MDGen (Jing et al. 2024), forward-simulation model for tetrapeptides. It generates 10 ns
at a time (1000 frames, 10 ps apart) and chains rollouts.

## Steps

```
git clone https://github.com/bjing2016/mdgen && cd mdgen          # install as its README says
huggingface-cli download bjing-mit/tetrapeptide-sims --repo-type dataset --local-dir data
huggingface-cli download bjing-mit/mdgen forward_sim.ckpt --local-dir .
python -m scripts.prep_sims --splits splits/4AA.csv --sim_dir data/4AA_sims --outdir data/4AA_data --num_workers 16 --suffix _i100 --stride 100
python sim_inference.py --sim_ckpt forward_sim.ckpt --data_dir data/4AA_data --suffix _i100 \
       --split splits/4AA_test.csv --num_rollouts 10 --num_frames 1000 --xtc --out_dir out/mdgen_test

pip install mdtraj scikit-learn
python /path/to/kinetics_ratio.py --md_dir data/4AA_sims --gen_dir out/mdgen_test --out mdgen_kinetics.csv
```

Check the folder names after the download; the commands assume the layout `data/4AA_sims/NAME/NAME.xtc`
that MDGen's own scripts use. MD frames are 100 fs apart, so the default `--md_stride 100` matches
the 10 ps spacing of the generated frames.

## What the script reports

For each peptide: the slowest and second relaxation time of MD and of the generated trajectory,
read through the same states (fitted on MD only), the same lag (100 ps) and the same estimator, and
their ratio. A ratio below 1 means the emulator relaxes too fast.

- `ratio_t1`, with a block-bootstrap interval per peptide.
- `null_ratio_t1`: second half of the MD trajectory against the first half. This is what the ratio
  looks like when nothing is wrong; the emulator's spread has to be compared with this spread.
- `ratio_acf`: the same question without a Markov model (decay time of the slowest MD coordinate).
- `resolved`: the MD timescale is more than 3 lags and less than a tenth of the trajectory. With
  100 ns of MD per peptide, slower processes cannot be judged.

The summary gives the median ratio over peptides with an interval, and the share below 1.

## Self-test

`make_test_systems.py` builds three systems from alanine dipeptide runs: independent MD (expected
ratio 1), MD at double speed (0.5) and at half speed (2). Result on 205 ns per side:
0.98 (0.93 to 1.04), 0.47 (0.45 to 0.50), 1.96 (1.86 to 2.07). The slight compression (0.47 instead
of 0.50) is expected: reading a faster process at the same lag in picoseconds is a slightly
different read-out.

## What decides the next step

- Median ratio clearly below 1 on resolved peptides, outside the MD-against-MD spread: existing
  emulators have the fault the toy predicts, and a method that fixes it has a target.
- Ratio consistent with 1: kinetics accuracy is not where the gap is for this emulator; the
  remaining arguments for a kinetic layer are control (editing rates) and calibration to experiment.

MDGen generates whole 10 ns windows jointly, so it is not a one-step emulator; the ratio also needs
to be run on a step-by-step model (for example Timewarp or ITO-style models on the same peptides)
before drawing a general conclusion.

## Running the first few peptides on a Mac (untested)

Not tried: these notes come from reading `sim_inference.py`, not from a run.

- The pinned install (`torch==1.12.1+cu113`) is a Linux GPU build. On a Mac install a current `torch` instead, and skip
  `pyEMMA` (only MDGen's own analysis scripts need it; `kinetics_ratio.py` does not).
- `sim_inference.py` sends everything to an NVIDIA GPU in four places (`.cuda()` three times, `.to('cuda')` once). Replace
  them with the Apple GPU, or with `cpu` if an operation is not supported there:

  ```
  sed -i '' -e "s/\.cuda()/.to(DEV)/g" -e "s/\.to('cuda')/.to(DEV)/" sim_inference.py
  # then add near the imports:   DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
  export PYTORCH_ENABLE_MPS_FALLBACK=1
  ```
- Do a handful of peptides, not all 100: download only their folders, and pass their names with `--pdb_id`.
  Time one peptide with `--num_rollouts 1` first; the full setting is `--num_rollouts 10` (100 ns).
- Five to ten peptides are enough for a first answer, because the script reports an interval and an MD-against-MD null per peptide.
