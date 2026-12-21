#!/usr/bin/env bash
# Tours de DAgger supplémentaires pour l'élève jusqu'à Pierre.
#   scripts/student_dagger.sh <modèle de départ> <premier tour> <beta> [<beta>…]
#   scripts/student_dagger.sh runs/student/brock2-dag2/model.pt 3 0.1 0.0
# Chaque tour : 24 parties (graines suivantes), l'élève joue 1 − beta des actions, le
# professeur étiquette ; réentraînement sur toutes les données ; évaluation sur
# 32 parties neuves (graines 500-531).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=(.venv/bin/python -m pokeblue.cli)
D=data/student
R=runs/student
model=$1; round=$2; shift 2
data=(--data $D/brock2)
seeds="0-31"
for k in $(seq 1 $((round - 1))); do
    data+=(--data "$D/brock2-dag$k"); seeds="$seeds,$((16 + 24 * k))-$((39 + 24 * k))"
done
for beta in "$@"; do
    first=$((16 + 24 * round)); last=$((first + 23))
    echo "=== DAgger $round (beta $beta, graines $first-$last) ($(date +%H:%M))"
    "${PY[@]}" student-record --seeds "$first-$last" --student "$model" --beta "$beta" \
        --out "$D/brock2-dag$round" 2>&1 | grep "parties atteignent"
    data+=(--data "$D/brock2-dag$round"); seeds="$seeds,$first-$last"
    "${PY[@]}" student-train "${data[@]}" --train-seeds "$seeds" --val-seeds 32-39 --epochs 8 \
        --init "$model" --out "$R/brock2-dag$round" 2>&1 | grep -E "^époque 8|imitation"
    model="$R/brock2-dag$round/model.pt"
    "${PY[@]}" student-eval --model "$model" --seeds 500-531 \
        --out "logs/eval/student/brock2-dag$round.json" 2>&1 | grep -E "parties|jalons"
    round=$((round + 1))
done
echo "=== FIN ($(date +%H:%M))"
