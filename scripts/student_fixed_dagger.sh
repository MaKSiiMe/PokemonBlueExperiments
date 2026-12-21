#!/usr/bin/env bash
# DAgger corrigé (21/12 au soir) sur la tranche Ondine : le professeur connaît le bouton
# réellement joué, ses marches au hasard sont écartées, il reprend la main quand l'élève
# tourne en rond ; les anciennes étiquettes « attendre » fausses sont filtrées au
# chargement. Deux tours, élève seul (beta 0), à partir de misty-dag4.
# Évaluation : graines 600-631 (comparables), puis 800-831 (vierges) pour le dernier.
#   scripts/student_fixed_dagger.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=(.venv/bin/python -m pokeblue.cli)
D=data/student
R=runs/student
REC=(--stop-at beat_misty --max-steps 30000 --beta 0)
EVAL=(--stop-at beat_misty --max-steps 40000 --stall-steps 25000)
data=(--data $D/brock2 --data $D/misty)
for d in $D/brock2-dag* $D/misty-dag* $D/misty-mem-dag*; do data+=(--data "$d"); done
seeds="0-31,40-135,200-231,240-407"
val="32-39,232-239"
model=$R/misty-dag4/model.pt
step() { echo "=== $1 ($(date +%H:%M))"; }

round=1
for first in 408 432; do
    last=$((first + 23)); name="misty-fix$round"
    step "$name : élève seul, graines $first-$last"
    "${PY[@]}" student-record --seeds "$first-$last" "${REC[@]}" --student "$model" \
        --out "$D/$name" 2>&1 | grep -E "parties atteignent|Error"
    data+=(--data "$D/$name"); seeds="$seeds,$first-$last"
    "${PY[@]}" student-train "${data[@]}" --train-seeds "$seeds" --val-seeds "$val" --epochs 5 \
        --init "$model" --out "$R/$name" 2>&1 | grep -E "^époque 5 |imitation|Error"
    model="$R/$name/model.pt"
    "${PY[@]}" student-eval --model "$model" "${EVAL[@]}" --seeds 600-631 \
        --out "logs/eval/student/$name.json" 2>&1 | grep -E "parties|jalons|Error"
    round=$((round + 1))
done
step "contrôle sur parties vierges"
"${PY[@]}" student-eval --model "$model" "${EVAL[@]}" --seeds 800-831 \
    --out "logs/eval/student/misty-fix2-fresh.json" 2>&1 | grep -E "parties|jalons|Error"
step "FIN"
