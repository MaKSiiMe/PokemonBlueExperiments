#!/usr/bin/env bash
# Reprise de la tranche Ondine après l'arrêt pour manque de mémoire (21/12) :
# entraîner DAgger 4 (déjà enregistré), DAgger 5 (beta 0), puis l'élève avec mémoire
# (scripts/student_memory.sh). Évaluation sur 32 parties neuves après chaque étape.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=(.venv/bin/python -m pokeblue.cli)
D=data/student
R=runs/student
REC=(--stop-at beat_misty --max-steps 30000)
EVAL=(--stop-at beat_misty --seeds 600-631 --max-steps 40000 --stall-steps 25000)
data=(--data $D/brock2 --data $D/misty)
for d in $D/brock2-dag1 $D/brock2-dag2 $D/brock2-dag3 $D/brock2-dag4 $D/misty-dag1 \
         $D/misty-dag2 $D/misty-dag3 $D/misty-dag4; do data+=(--data "$d"); done
seeds="0-31,40-135,200-231,240-335"
val="32-39,232-239"
step() { echo "=== $1 ($(date +%H:%M))"; }
evaluate() {
    "${PY[@]}" student-eval --model "$R/$1/model.pt" "${EVAL[@]}" \
        --out "logs/eval/student/$1.json" 2>&1 | grep -E "parties|jalons"
}

step "DAgger 4 : entraînement"
"${PY[@]}" student-train "${data[@]}" --train-seeds "$seeds" --val-seeds "$val" --epochs 6 \
    --init $R/misty-dag2/model.pt --out $R/misty-dag4 2>&1 | grep -E "^époque 6 |imitation|Error"
evaluate misty-dag4

step "DAgger 5 (beta 0, graines 336-359)"
"${PY[@]}" student-record --seeds 336-359 "${REC[@]}" --student $R/misty-dag4/model.pt \
    --beta 0.0 --out $D/misty-dag5 2>&1 | grep "parties atteignent"
data+=(--data $D/misty-dag5); seeds="$seeds,336-359"
"${PY[@]}" student-train "${data[@]}" --train-seeds "$seeds" --val-seeds "$val" --epochs 6 \
    --init $R/misty-dag4/model.pt --out $R/misty-dag5 2>&1 | grep -E "^époque 6 |imitation|Error"
evaluate misty-dag5
echo "=== FIN ($(date +%H:%M))"
