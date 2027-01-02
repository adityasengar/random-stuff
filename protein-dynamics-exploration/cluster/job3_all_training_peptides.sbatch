#!/bin/bash
#SBATCH --job-name=pep-all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
# Job 3: Exp 18 to 20 on all 3,109 training tetrapeptides instead of 400 (the test peptides are the same 100).
# NOT RUN YET. Set partition/account. The download streams one trajectory at a time (about 0.23 GB each, 720 GB in
# total passing through, 10 GB kept as torsion files) and can be restarted. The GPU is optional: the networks are small.
# This is the scale-up of the laptop experiments, not yet a trained emulator: the generator is still a lookup of frames.
set -euo pipefail
REPO=${REPO:?set REPO to the protein-dynamics-exploration folder of this repository}; WORK=${WORK:-$PWD/pep_all_work}
export PEP_DATA="$WORK/torsions"; export PEP_TAG=all; export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$WORK" && cd "$WORK"
if [ ! -d venv ]; then python3 -m venv venv && . venv/bin/activate && pip install numpy scipy scikit-learn mdtraj torch; else . venv/bin/activate; fi
cd "$REPO/pep4"
python fetch_torsions.py --split 4AA_test.csv  --out "$PEP_DATA" --tmp "$WORK/tmp" --workers 16
python fetch_torsions.py --split 4AA_train.csv --out "$PEP_DATA" --tmp "$WORK/tmp" --workers 16
mkdir -p exp18_runs_all exp19_runs_all exp20_runs_all
python exp18_pooling.py                 > exp18_runs_all/test.txt
python exp19_classifier.py --steps 40000 > exp19_runs_all/test.txt        # four times the steps for eight times the data: a guess, check the held-out curve
python exp20_rollout.py --steps 40000    > exp20_runs_all/test.txt
