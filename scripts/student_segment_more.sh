#!/usr/bin/env bash
# Tours de DAgger supplémentaires sur la tranche Ondine (après student_segment.sh).
#   scripts/student_segment_more.sh <modèle de départ> <premier tour> <beta> [<beta>…]
#   scripts/student_segment_more.sh runs/student/misty-dag2/model.pt 4 0.1 0.0
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=(.venv/bin/python -m pokeblue.cli)
D=data/student
R=runs/student
STOP=beat_misty
REC=(--stop-at $STOP --max-steps 30000)
EVAL=(--stop-at $STOP --seeds 600-631 --max-steps 40000 --stall-steps 25000)
model=$1; round=$2; shift 2
data=(--data $D/brock2 --data $D/brock2-dag1 --data $D/brock2-dag2 --data $D/brock2-dag3
      --data $D/brock2-dag4 --data $D/misty)
seeds="0-31,40-135,200-231"
for k in $(seq 1 $((round - 1))); do
    first=$((240 + 24 * (k - 1)))
    data+=(--data "$D/misty-dag$k"); seeds="$seeds,$first-$((first + 23))"
done
for beta in "$@"; do
    first=$((240 + 24 * (round - 1))); last=$((first + 23))
    echo "=== DAgger $round (beta $beta, graines $first-$last) ($(date +%H:%M))"
    "${PY[@]}" student-record --seeds "$first-$last" "${REC[@]}" --student "$model" \
        --beta "$beta" --out "$D/misty-dag$round" 2>&1 | grep "parties atteignent"
    data+=(--data "$D/misty-dag$round"); seeds="$seeds,$first-$last"
    "${PY[@]}" student-train "${data[@]}" --train-seeds "$seeds" --val-seeds 32-39,232-239 \
        --epochs 6 --init "$model" --out "$R/misty-dag$round" 2>&1 | grep -E "^époque 6 |imitation"
    model="$R/misty-dag$round/model.pt"
    "${PY[@]}" student-eval --model "$model" "${EVAL[@]}" \
        --out "logs/eval/student/misty-dag$round.json" 2>&1 | grep -E "parties|jalons"
    round=$((round + 1))
done
echo "=== FIN ($(date +%H:%M))"
