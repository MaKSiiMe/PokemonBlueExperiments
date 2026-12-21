#!/usr/bin/env bash
# L'élève jusqu'à Pierre : professeur → imitation → 2 tours de DAgger, avec une
# évaluation (16 parties neuves, graines 500-515) après chaque étape.
#   scripts/student_pipeline.sh            (~1 h 15 sur le Legion)
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=(.venv/bin/python -m pokeblue.cli)
D=data/student
R=runs/student
mkdir -p logs/eval/student

step() { echo "=== $1 ($(date +%H:%M))"; }
evaluate() {
    "${PY[@]}" student-eval --model "$R/$1/model.pt" --seeds 500-515 \
        --out "logs/eval/student/$1.json" 2>&1 | grep -E "parties|jalons"
}

step "professeur : 40 parties"
"${PY[@]}" student-record --seeds 0-39 --out $D/brock2 2>&1 | grep "parties atteignent"
step "imitation"
"${PY[@]}" student-train --data $D/brock2 --train-seeds 0-31 --val-seeds 32-39 --epochs 12 \
    --out $R/brock2-bc 2>&1 | grep -E "^époque 12|imitation"
evaluate brock2-bc

step "DAgger 1 (beta 0,5)"
"${PY[@]}" student-record --seeds 40-63 --student $R/brock2-bc/model.pt --beta 0.5 \
    --out $D/brock2-dag1 2>&1 | grep "parties atteignent"
"${PY[@]}" student-train --data $D/brock2 --data $D/brock2-dag1 --train-seeds 0-31,40-63 \
    --val-seeds 32-39 --epochs 8 --init $R/brock2-bc/model.pt --out $R/brock2-dag1 2>&1 \
    | grep -E "^époque 8|imitation"
evaluate brock2-dag1

step "DAgger 2 (beta 0,25)"
"${PY[@]}" student-record --seeds 64-87 --student $R/brock2-dag1/model.pt --beta 0.25 \
    --out $D/brock2-dag2 2>&1 | grep "parties atteignent"
"${PY[@]}" student-train --data $D/brock2 --data $D/brock2-dag1 --data $D/brock2-dag2 \
    --train-seeds 0-31,40-87 --val-seeds 32-39 --epochs 8 --init $R/brock2-dag1/model.pt \
    --out $R/brock2-dag2 2>&1 | grep -E "^époque 8|imitation"
evaluate brock2-dag2
step "FIN"
