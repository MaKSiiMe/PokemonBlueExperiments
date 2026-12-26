#!/usr/bin/env bash
# Élève avec mémoire courte (student/memory.py), tranche Ondine : entraînement de zéro
# sur toutes les données, puis 2 tours de DAgger ; évaluation après chaque étape.
# Attend la fin de student_segment_more.sh (journal donné en argument).
#   scripts/student_memory.sh runs/logs/student_misty_more.log
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=(.venv/bin/python -m pokeblue.cli)
D=data/student
R=runs/student
until grep -q "=== FIN" "$1" 2>/dev/null; do sleep 30; done
STOP=beat_misty
REC=(--stop-at $STOP --max-steps 30000)
EVAL=(--stop-at $STOP --seeds 600-631 --max-steps 40000 --stall-steps 25000)
data=(--data $D/brock2 --data $D/misty)
for d in $D/brock2-dag* $D/misty-dag*; do data+=(--data "$d"); done
seeds="0-31,40-135,200-231,240-359"
val="32-39,232-239"

step() { echo "=== $1 ($(date +%H:%M))"; }
evaluate() {
    "${PY[@]}" student-eval --model "$R/$1/model.pt" "${EVAL[@]}" \
        --out "logs/eval/student/$1.json" 2>&1 | grep -E "parties|jalons"
}

step "élève avec mémoire, de zéro"
"${PY[@]}" student-train "${data[@]}" --train-seeds "$seeds" --val-seeds "$val" --epochs 10 \
    --memory --out $R/misty-mem 2>&1 | grep -E "^époque 10 |imitation|Error"
evaluate misty-mem
model=$R/misty-mem/model.pt

round=1
for beta in 0.25 0.1; do
    first=$((360 + 24 * (round - 1))); last=$((first + 23))
    step "DAgger mémoire $round (beta $beta, graines $first-$last)"
    "${PY[@]}" student-record --seeds "$first-$last" "${REC[@]}" --student "$model" \
        --beta "$beta" --out "$D/misty-mem-dag$round" 2>&1 | grep "parties atteignent"
    data+=(--data "$D/misty-mem-dag$round"); seeds="$seeds,$first-$last"
    "${PY[@]}" student-train "${data[@]}" --train-seeds "$seeds" --val-seeds "$val" --epochs 6 \
        --memory --init "$model" --out "$R/misty-mem-dag$round" 2>&1 | grep -E "^époque 6 |imitation"
    evaluate "misty-mem-dag$round"
    model="$R/misty-mem-dag$round/model.pt"
    round=$((round + 1))
done
step "FIN"
