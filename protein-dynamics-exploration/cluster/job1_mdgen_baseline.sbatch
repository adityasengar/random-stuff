#!/bin/bash
#SBATCH --job-name=mdgen-baseline
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=08:00:00
# Job 1: MDGen on the 100 test tetrapeptides, scored for kinetics. NOT RUN YET: the commands were checked against the
# MDGen repository and the Hugging Face listings, not executed. Set partition/account for your cluster, and WORK.
# Needs about 30 GB of disk. Run from anywhere:  sbatch job1_mdgen_baseline.sbatch   (or: bash job1_mdgen_baseline.sbatch)
set -euo pipefail
WORK=${WORK:-$PWD/mdgen_work}                     # where MDGen, its data and its output go
REPO=${REPO:?set REPO to the protein-dynamics-exploration folder of this repository}   # this repository's protein-dynamics-exploration folder
REPS=${REPS:-3}                                   # independent 100 ns generations per peptide (MDGen sets no seed)
mkdir -p "$WORK" && cd "$WORK"

if [ ! -d mdgen ]; then
  git clone https://github.com/bjing2016/mdgen && (cd mdgen && git checkout 81482a403b)
  python3.12 -m venv venv && . venv/bin/activate
  pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
  pip install pytorch_lightning==2.4.0 "numpy<2" pandas scipy mdtraj biopython wandb dm-tree einops torchdiffeq fair-esm tqdm scikit-learn huggingface_hub
  sed -i 's/args\.atlas_dir/args.sim_dir/g' mdgen/scripts/prep_sims.py
  sed -i 's/return data\[ranges\]/return data[tuple(ranges)]/' mdgen/mdgen/tensor_utils.py
else
  . venv/bin/activate
fi
cd mdgen
NAMES=$(tail -n +2 splits/4AA_test.csv | cut -d, -f1)
INC=(); for n in $NAMES; do INC+=("4AA_sims/$n/$n.xtc" "4AA_sims/$n/$n.pdb"); done
hf download bjing-mit/tetrapeptide-sims --repo-type dataset --local-dir data --include "${INC[@]}"     # about 23 GB
[ -f forward_sim.ckpt ] || hf download bjing-mit/mdgen forward_sim.ckpt --local-dir .
[ -d data/4AA_data ] || python -m scripts.prep_sims --split splits/4AA_test.csv --sim_dir data/4AA_sims --outdir data/4AA_data --num_workers 10 --suffix _i100 --stride 100

# smoke test first: one peptide, one 10 ns window
python sim_inference.py --sim_ckpt forward_sim.ckpt --data_dir data/4AA_data --suffix _i100 --split splits/4AA_test.csv --pdb_id FLRH --num_rollouts 1 --num_frames 1000 --xtc --out_dir out/smoke

for r in $(seq 0 $((REPS - 1))); do
  [ -d out/rep$r ] || python sim_inference.py --sim_ckpt forward_sim.ckpt --data_dir data/4AA_data --suffix _i100 --split splits/4AA_test.csv --num_rollouts 10 --num_frames 1000 --xtc --out_dir out/rep$r
done

# analysis (CPU). Peptide level: slowest timescale, generated / MD. Unit level: transitions and relaxation times per torsion.
P="$REPO/pep4"; export PEP_DATA="$WORK/torsions_md"
python "$P/fetch_torsions.py" --split "$P/4AA_test.csv" --local data/4AA_sims --out "$WORK/torsions_md" --tmp "$WORK/tmp" --stride 10 --workers 10
for r in $(seq 0 $((REPS - 1))); do
  python "$REPO/cluster/kinetics_ratio.py" --md_dir data/4AA_sims --gen_dir out/rep$r --out "$WORK/mdgen_kinetics_rep$r.csv"
  python "$REPO/cluster/kinetics_ratio.py" --md_dir data/4AA_sims --gen_dir out/rep$r --out "$WORK/mdgen_kinetics_rep${r}_bb.csv" --features backbone
  python "$P/fetch_torsions.py" --split "$P/4AA_test.csv" --local out/rep$r --out "$WORK/torsions_rep$r" --tmp "$WORK/tmp" --stride 1 --workers 10
  (cd "$P" && python exp20_external.py --ref "$WORK/torsions_md" --gen "$WORK/torsions_rep$r" --gen_dt_ps 10 --out "$WORK/mdgen_units_rep$r.json") | tee "$WORK/mdgen_units_rep$r.txt"
done
