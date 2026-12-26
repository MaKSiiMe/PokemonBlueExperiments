#!/usr/bin/env bash
# Tranche suivante de l'élève : jusqu'à Ondine (beat_misty), à partir du modèle
# « jusqu'à Pierre ». Le professeur joue des parties complètes depuis l'écran titre ;
# l'imitation mélange toutes les données (tranche Pierre comprise) ; 3 tours de DAgger ;
# évaluation sur 32 parties neuves jusqu'à Ondine après chaque étape.
#   scripts/student_segment.sh            (~1 h 30 sur le Legion)
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=(.venv/bin/python -m pokeblue.cli)
D=data/student
R=runs/student
STOP=beat_misty
REC=(--stop-at $STOP --max-steps 30000)
EVAL=(--stop-at $STOP --seeds 600-631 --max-steps 40000 --stall-steps 25000)
mkdir -p logs/eval/student

# Données de la tranche Pierre (graines distinctes d'un dossier à l'autre).
data=(--data $D/brock2 --data $D/brock2-dag1 --data $D/brock2-dag2 --data $D/brock2-dag3
      --data $D/brock2-dag4)
seeds="0-31,40-135"
val="32-39,232-239"
model=$R/brock2-dag3/model.pt

step() { echo "=== $1 ($(date +%H:%M))"; }
train() {   # nom époques
    "${PY[@]}" student-train "${data[@]}" --train-seeds "$seeds" --val-seeds "$val" \
        --epochs "$2" --init "$model" --out "$R/$1" 2>&1 | grep -E "^époque $2 |imitation"
    model="$R/$1/model.pt"
    "${PY[@]}" student-eval --model "$model" "${EVAL[@]}" \
        --out "logs/eval/student/$1.json" 2>&1 | grep -E "parties|jalons"
}

step "professeur : 40 parties jusqu'à Ondine"
"${PY[@]}" student-record --seeds 200-239 "${REC[@]}" --out $D/misty 2>&1 | grep "parties atteignent"
data+=(--data $D/misty); seeds="$seeds,200-231"
step "imitation"
train misty-bc 8

round=1
for beta in 0.5 0.25 0.1; do
    first=$((240 + 24 * (round - 1))); last=$((first + 23))
    step "DAgger $round (beta $beta, graines $first-$last)"
    "${PY[@]}" student-record --seeds "$first-$last" "${REC[@]}" --student "$model" \
        --beta "$beta" --out "$D/misty-dag$round" 2>&1 | grep "parties atteignent"
    data+=(--data "$D/misty-dag$round"); seeds="$seeds,$first-$last"
    train "misty-dag$round" 6
    round=$((round + 1))
done
step "FIN"
