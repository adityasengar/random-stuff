#!/bin/bash
#SBATCH --job-name=long-md
#SBATCH --array=0-16
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=72:00:00
# Job 2: 1 microsecond of MD for 17 test tetrapeptides, with the protocol of the MDGen data set (MDGen's own script:
# amber14 + TIP3P-FB, 350 K, Langevin 0.3 / ps, 2 fs, NPT), so that backbone flips get a reference.
# NOT RUN YET. Set partition/account. Expected speed is roughly 1 microsecond per GPU-day for a system this small
# (not measured). One array task per peptide; without SLURM:  SLURM_ARRAY_TASK_ID=0 bash job2_long_md.sbatch
set -euo pipefail
WORK=${WORK:-$PWD/long_md_work}; REPO=${REPO:?set REPO to the protein-dynamics-exploration folder of this repository}; NS=${NS:-1000}
# every sixth test peptide in alphabetical order (fixed before any result was looked at)
NAMES=(AASF CACS CPYV EHEV FKKL GLIL IHNV IWHF KSIY LQMG MWQK PGKM QNWV RTVD SNSF VIYH YCPF)
n=${NAMES[$SLURM_ARRAY_TASK_ID]}
mkdir -p "$WORK/start" "$WORK/sims" && cd "$WORK"
if [ ! -d mdgen ]; then git clone https://github.com/bjing2016/mdgen && (cd mdgen && git checkout 81482a403b); fi
if [ ! -d venv ]; then python3 -m venv venv && . venv/bin/activate && pip install openmm mdtraj pandas numpy tables pdbfixer; else . venv/bin/activate; fi
# start from the structure the public 100 ns run was saved with (heavy atoms; hydrogens and water are added by the script)
[ -f start/$n.pdb ] || curl -L --fail -s -o start/$n.pdb "https://huggingface.co/datasets/bjing-mit/tetrapeptide-sims/resolve/main/4AA_sims/$n/$n.pdb"
cd mdgen
[ -f "$WORK/sims/$n/$n.xtc" ] || python -m scripts.run_peptide_sim --pdb_id $n --indir "$WORK/start" --outdir "$WORK/sims" --sim_ns $NS --save_ps 1.0 --md_device CUDA
# torsions every 1 ps, in the format of the experiments
python "$REPO/pep4/fetch_torsions.py" --split "$REPO/pep4/4AA_test.csv" --local "$WORK/sims" --out "$WORK/torsions_1us" --tmp "$WORK/tmp" --stride 1 --workers 1
