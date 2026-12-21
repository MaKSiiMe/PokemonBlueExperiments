#!/usr/bin/env bash
# Tranche Major Bob (3e badge), avec l'observation en paliers (obs.EXTRAS).
# 1. attend les 40 parties du professeur (data/student/surge) ;
# 2. recalcule l'observation des parties utiles en les rejouant (data/student/v2) ;
# 3. imitation à partir de misty-fix2 (nouvelles entrées à zéro), puis 3 tours de DAgger ;
# 4. évaluation après chaque étape sur les graines 600-631 : le taux « Ondine » se compare
#    aux 27/32 de misty-fix2 ; contrôle final sur parties vierges (1100-1131).
# Relançable : le recalcul saute les parties déjà faites.
#   scripts/student_surge.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=(.venv/bin/python -m pokeblue.cli)
D=data/student
V=$D/v2
R=runs/student
REC=(--stop-at beat_lt_surge --max-steps 45000)
EVAL=(--stop-at beat_lt_surge --max-steps 60000 --stall-steps 25000)
val="32-39,232-239,536-539"
step() { echo "=== $1 ($(date +%H:%M))"; }

step "recalcul de l'observation"
"${PY[@]}" student-reencode $D/brock2 $D/misty $D/misty-fix1 $D/misty-fix2 $D/misty-dag2 \
    $D/misty-dag4 --workers 8 --out $V 2>&1 | grep -E "parties|Error"
while pgrep -f "student-record --seeds 500-539" > /dev/null; do sleep 15; done
"${PY[@]}" student-reencode $D/surge --workers 10 --out $V 2>&1 | grep -E "parties|Error"

data=()
for d in brock2 misty misty-fix1 misty-fix2 misty-dag2 misty-dag4 surge; do data+=(--data "$V/$d"); done
seeds="0-31,200-231,264-287,312-335,408-455,500-535"
model=$R/misty-fix2/model.pt

train_eval() {   # nom époques
    "${PY[@]}" student-train "${data[@]}" --train-seeds "$seeds" --val-seeds "$val" \
        --epochs "$2" --init "$model" --out "$R/$1" 2>&1 | grep -E "^époque $2 |imitation|Error"
    model="$R/$1/model.pt"
    "${PY[@]}" student-eval --model "$model" "${EVAL[@]}" --seeds 600-631 --workers 10 \
        --out "logs/eval/student/$1.json" 2>&1 | grep -E "parties|jalons|Error"
}

step "imitation"
train_eval surge-bc 6

round=1
for beta in 0.5 0.0 0.0; do
    first=$((1000 + 24 * (round - 1))); last=$((first + 23))
    step "DAgger $round (beta $beta, graines $first-$last)"
    "${PY[@]}" student-record --seeds "$first-$last" "${REC[@]}" --student "$model" \
        --beta "$beta" --workers 10 --out "$V/surge-dag$round" 2>&1 \
        | grep -E "parties atteignent|Error"
    data+=(--data "$V/surge-dag$round"); seeds="$seeds,$first-$last"
    train_eval "surge-dag$round" 5
    round=$((round + 1))
done
step "contrôle du dernier modèle sur parties vierges"
"${PY[@]}" student-eval --model "$model" "${EVAL[@]}" --seeds 1100-1131 --workers 10 \
    --out "logs/eval/student/surge-dag3-fresh.json" 2>&1 | grep -E "parties|jalons|Error"
step "FIN"
