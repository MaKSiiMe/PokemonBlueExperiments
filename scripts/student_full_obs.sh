#!/usr/bin/env bash
# Observation complète (obs.FULL et personnages à l'écran), comparée à un témoin.
# 1. recalcule l'observation de toutes les parties en les rejouant (data/student/v3) ;
# 2. imitation à partir de surge-dag3, avec les nouvelles informations ;
# 3. témoin : mêmes parties, même départ, mêmes époques, ancienne observation ;
# 4. élève seul sur les graines 600-631 et 1100-1131 (surge-dag3 : 13/32 et 13/32).
# Relançable : parties recalculées, modèles et évaluations déjà faits sont gardés.
#   scripts/student_full_obs.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=(.venv/bin/python -W ignore -m pokeblue.cli)
SETS=(brock2 misty misty-fix1 misty-fix2 misty-dag2 misty-dag4 surge surge-dag1 surge-dag2 surge-dag3)
SEEDS="0-31,200-231,264-287,312-335,408-455,500-535,1000-1071"
VAL="32-39,232-239,536-539"
EVAL=(--stop-at beat_lt_surge --max-steps 60000 --stall-steps 25000 --workers 10)
quiet() { grep -vE "pynvml|[Gg]ym|^$"; }
step() { echo "=== $1 ($(date +%H:%M))"; }

step "recalcul de l'observation"
"${PY[@]}" student-reencode "${SETS[@]/#/data/student/v2/}" --workers 10 --out data/student/v3 2>&1 | quiet || exit 1

data=(); for d in "${SETS[@]}"; do data+=(--data "data/student/v3/$d"); done
train_eval() {   # nom, options
    local name=$1; shift
    step "entraînement $name"
    if [ ! -f "runs/student/$name/metrics.json" ]; then
        "${PY[@]}" student-train "${data[@]}" --train-seeds "$SEEDS" --val-seeds "$VAL" --epochs 6 \
            --init runs/student/surge-dag3/model.pt --out "runs/student/$name" "$@" 2>&1 | quiet || exit 1
    fi
    for seeds in 600-631 1100-1131; do
        step "parties de $name, graines $seeds"
        [ -f "logs/eval/student/$name-$seeds.json" ] || "${PY[@]}" student-eval \
            --model "runs/student/$name/model.pt" "${EVAL[@]}" --seeds "$seeds" \
            --out "logs/eval/student/$name-$seeds.json" 2>&1 | quiet || exit 1
    done
}
train_eval full-obs
train_eval full-obs-temoin --old-obs
step "FIN"
