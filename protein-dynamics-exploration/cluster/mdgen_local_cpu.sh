#!/bin/bash
# MDGen forward simulation of the test tetrapeptides on a CPU (written for an Apple-silicon laptop, 29 Dec 2026).
# The published sampler is unchanged: the only edits to MDGen are the device (cpu instead of cuda), an optional
# seed, skipping peptides already done, and the two fixes of cluster/README.md. About 2 minutes per 10 ns window.
#
#   WORK=/path/to/mdgen_work bash mdgen_local_cpu.sh setup          # clone, environment, patches, checkpoint
#   WORK=/path/to/mdgen_work bash mdgen_local_cpu.sh run 0 2        # worker 0 of 2: lines 0, 2, 4, ... of mdgen_local_order.txt
#
# mdgen_local_order.txt is the 100 test peptides in a fixed random order (seed 0), so any prefix is a random sample.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"; WORK=${WORK:?set WORK}; M="$WORK/mdgen"; PY="$M/.venv/bin/python"
URL=https://huggingface.co/datasets/bjing-mit/tetrapeptide-sims/resolve/main/4AA_sims
if [ "$1" = setup ]; then
  mkdir -p "$WORK"; cd "$WORK"; [ -d mdgen ] || git clone -q https://github.com/bjing2016/mdgen
  cd mdgen; git checkout -q 81482a403b
  [ -d .venv ] || uv venv -q --python 3.12 .venv
  uv pip install -q --python .venv/bin/python torch==2.4.1 pytorch_lightning==2.4.0 "numpy<2" pandas scipy mdtraj biopython wandb dm-tree einops torchdiffeq fair-esm tqdm scikit-learn huggingface_hub
  "$PY" - <<'PATCH'
s = open("sim_inference.py").read()
if "--device" not in s:
    s = s.replace("parser.add_argument('--split', type=str, default='splits/4AA_test.csv')", "parser.add_argument('--split', type=str, default='splits/4AA_test.csv')\nparser.add_argument('--device', type=str, default='cuda')\nparser.add_argument('--seed', type=int, default=None)")
    assert s.count(".cuda()") == 3; s = s.replace(".cuda()", ".to(args.device)")
    s = s.replace("NewMDGenWrapper.load_from_checkpoint(args.sim_ckpt)", "NewMDGenWrapper.load_from_checkpoint(args.sim_ckpt, map_location=args.device)")
    s = s.replace("model.eval().to('cuda')", "model.eval().to(args.device)\n    if args.seed is not None:\n        torch.manual_seed(args.seed); np.random.seed(args.seed)")
    old = "        if args.pdb_id and name not in args.pdb_id:\n            continue\n"
    s = s.replace(old, old + "        if os.path.exists(os.path.join(args.out_dir, f'{name}.xtc')):\n            continue\n")
    open("sim_inference.py", "w").write(s)
p = open("scripts/prep_sims.py").read(); open("scripts/prep_sims.py", "w").write(p.replace("args.atlas_dir", "args.sim_dir"))
t = open("mdgen/tensor_utils.py").read(); open("mdgen/tensor_utils.py", "w").write(t.replace("return data[ranges]", "return data[tuple(ranges)]"))
PATCH
  mkdir -p ckpt; [ -s ckpt/forward_sim.ckpt ] || curl -sSL -o ckpt/forward_sim.ckpt https://huggingface.co/bjing-mit/mdgen/resolve/main/forward_sim.ckpt
  echo "setup done in $M"; exit 0
fi
# a second, independent run: REP=rep1 SEED0=1000 bash mdgen_local_cpu.sh run W NW
W=$2; NW=$3; REP=${REP:-rep0}; SEED0=${SEED0:-0}; cd "$M"; mkdir -p data/4AA_data splits out/$REP logs; i=-1
while read -r n; do
  i=$((i + 1)); [ $((i % NW)) -eq "$W" ] || continue
  [ -s "out/$REP/$n.xtc" ] && continue
  printf 'name,seqres\n%s,%s\n' "$n" "$n" > "splits/one_$n.csv"
  if [ ! -s "data/4AA_data/${n}_i100.npy" ]; then
    mkdir -p "data/4AA_sims/$n"
    for e in xtc pdb; do curl -sSL --retry 5 -o "data/4AA_sims/$n/$n.$e" "$URL/$n/$n.$e"; done
    "$PY" -m scripts.prep_sims --split "splits/one_$n.csv" --sim_dir data/4AA_sims --outdir data/4AA_data --num_workers 1 --suffix _i100 --stride 100 > /dev/null 2>&1
    rm -f "data/4AA_sims/$n/$n.xtc"                      # the MD trajectory is only needed for the starting frame
  fi
  t0=$(date +%s)
  "$PY" sim_inference.py --sim_ckpt ckpt/forward_sim.ckpt --data_dir data/4AA_data --suffix _i100 --split "splits/one_$n.csv" --pdb_id "$n" \
      --num_rollouts 10 --num_frames 1000 --xtc --out_dir "out/$REP.tmp_$n" --device cpu --seed "$((i + SEED0))" > "logs/$REP.$n.log" 2>&1
  mv "out/$REP.tmp_$n/$n.xtc" "out/$REP/$n.xtc"; mv "out/$REP.tmp_$n/$n.pdb" "out/$REP/$n.pdb"; rmdir "out/$REP.tmp_$n"
  echo "$(date '+%d %b %H:%M') worker $W: $i $n done in $(( $(date +%s) - t0 )) s"
done < "$HERE/mdgen_local_order.txt"
echo "worker $W finished"
