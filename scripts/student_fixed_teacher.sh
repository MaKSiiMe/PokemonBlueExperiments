#!/usr/bin/env bash
# Élève réentraîné de zéro sur les étiquettes du professeur corrigé (26/12).
# 1. rejoue les parties : observation (avec la mémoire des poubelles) et étiquettes
#    refaites par le professeur actuel (data/student/v4) ;
# 2. imitation de zéro, pas décroissant ;
# 3. élève seul sur 600-631 et 1100-1131, puis sur des graines vierges (1200-1231) ;
# 4. surge-dag3, l'ancien meilleur modèle, sur les mêmes graines vierges.
# Relançable : parties, modèle et évaluations déjà faits sont gardés.
#   scripts/student_fixed_teacher.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=(.venv/bin/python -W ignore -m pokeblue.cli)
SETS=(brock2 misty misty-fix1 misty-fix2 misty-dag2 misty-dag4 surge surge-dag1 surge-dag2 surge-dag3)
SEEDS="0-31,200-231,264-287,312-335,408-455,500-535,1000-1071"
VAL="32-39,232-239,536-539"
NAME=fixed-teacher
EVAL=(--stop-at beat_lt_surge --max-steps 60000 --stall-steps 25000 --workers 10)
quiet() { grep -vE "pynvml|[Gg]ym|^$"; }
step() { echo "=== $1 ($(date +%H:%M))"; }
play() {   # modèle, graines
    step "parties de $1, graines $2"
    [ -f "logs/eval/student/$1-$2.json" ] || "${PY[@]}" student-eval --model "runs/student/$1/model.pt" \
        "${EVAL[@]}" --seeds "$2" --out "logs/eval/student/$1-$2.json" 2>&1 | quiet || exit 1
}

step "recalcul de l'observation et des étiquettes"
"${PY[@]}" student-reencode "${SETS[@]/#/data/student/v3/}" --relabel --workers 10 \
    --out data/student/v4 2>&1 | quiet || exit 1

data=(); for d in "${SETS[@]}"; do data+=(--data "data/student/v4/$d"); done
step "entraînement $NAME"
[ -f "runs/student/$NAME/metrics.json" ] || "${PY[@]}" student-train "${data[@]}" --train-seeds "$SEEDS" \
    --val-seeds "$VAL" --epochs 10 --out "runs/student/$NAME" 2>&1 | quiet || exit 1

for seeds in 1200-1231 600-631 1100-1131; do play $NAME $seeds; done
play surge-dag3 1200-1231
step "FIN"
