#!/bin/bash
# Scores the MDGen trajectories finished so far (mdgen_local_cpu.sh) and the analog generator on the same peptides,
# both through pep4/exp20_external.py.   WORK=/path/to/mdgen_work PY=/path/to/python bash score_mdgen_local.sh [rep0]
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"; P="$HERE/../pep4"; WORK=${WORK:?set WORK}; PY=${PY:-python}; REP=${1:-rep0}; M="$WORK/mdgen"
export PYTHONDONTWRITEBYTECODE=1
( echo name,seqres; for f in "$M"/out/$REP/*.xtc; do n=$(basename "$f" .xtc); echo "$n,$n"; done ) > "$WORK/done_$REP.csv"
N=$(( $(wc -l < "$WORK/done_$REP.csv") - 1 )); echo "$N peptides finished in $REP"
cd "$P"
"$PY" fetch_torsions.py --split "$WORK/done_$REP.csv" --local "$M/out/$REP" --out "$WORK/torsions_mdgen_$REP" --tmp "$WORK/tmp" --stride 1 --workers 4 > "$WORK/fetch_$REP.log" 2>&1
echo; echo "== MDGen, one 100 ns trajectory per peptide"
"$PY" exp20_external.py --split "$WORK/done_$REP.csv" --ref data --gen "$WORK/torsions_mdgen_$REP" --gen_dt_ps 10 --out "$WORK/score_mdgen_${REP}_n$N.json"
for r in rep0 rep1; do
  echo; echo "== analog generator, one 100 ns trajectory per peptide ($r), same peptides"
  "$PY" exp20_external.py --split "$WORK/done_$REP.csv" --ref data --gen "$WORK/analog_test/$r" --gen_dt_ps 50 --out "$WORK/score_analog_${r}_n$N.json"
done
