#!/usr/bin/env bash
# Élève à l'observation complète, corrigé dans ses propres impasses (26/12 au soir).
# 1. fixed-teacher joue 64 parties, le professeur corrigé les étiquette (DAgger, beta 0) ;
# 2. anciennes parties rejouées : observation et étiquettes à jour (data/student/v5) ;
# 3. imitation de zéro sur le tout ;
# 4. élève seul, puis surge-dag3 (ancien meilleur), sur 64 graines vierges (1400-1463).
# Relançable : parties, modèle et évaluations déjà faits sont gardés.
#   scripts/student_full_dagger.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=(.venv/bin/python -W ignore -m pokeblue.cli)
V=data/student/v5
SETS=(brock2 misty misty-fix1 misty-fix2 misty-dag2 misty-dag4 surge surge-dag1 surge-dag2 surge-dag3)
DAG=1500-1563
SEEDS="0-31,200-231,264-287,312-335,408-455,500-535,1000-1071,$DAG"
VAL="32-39,232-239,536-539"
NAME=full-dag1
EVAL=(--stop-at beat_lt_surge --max-steps 60000 --stall-steps 25000 --workers 10)
quiet() { grep -vE "pynvml|[Gg]ym|SDL2|^$"; }
step() { echo "=== $1 ($(date +%H:%M))"; }

step "DAgger : fixed-teacher joue $DAG"
[ -f "$V/$NAME/.fait" ] || { "${PY[@]}" student-record --seeds "$DAG" --stop-at beat_lt_surge \
    --max-steps 60000 --student runs/student/fixed-teacher/model.pt --beta 0.0 --workers 10 \
    --out "$V/$NAME" 2>&1 | quiet && touch "$V/$NAME/.fait"; } || exit 1

step "recalcul de l'observation et des étiquettes"
"${PY[@]}" student-reencode "${SETS[@]/#/data/student/v3/}" --relabel --workers 10 --out "$V" \
    2>&1 | quiet || exit 1

data=(); for d in "${SETS[@]}" "$NAME"; do data+=(--data "$V/$d"); done
step "entraînement $NAME"
[ -f "runs/student/$NAME/metrics.json" ] || "${PY[@]}" student-train "${data[@]}" --train-seeds "$SEEDS" \
    --val-seeds "$VAL" --epochs 10 --out "runs/student/$NAME" 2>&1 | quiet || exit 1

for model in "$NAME" surge-dag3; do
    step "parties de $model, graines 1400-1463"
    out="logs/eval/student/$model-1400-1463.json"
    [ -f "$out" ] || "${PY[@]}" student-eval --model "runs/student/$model/model.pt" "${EVAL[@]}" \
        --seeds 1400-1463 --out "$out" 2>&1 | quiet || exit 1
done
step "FIN"
