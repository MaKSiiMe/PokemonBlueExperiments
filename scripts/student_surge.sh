#!/usr/bin/env bash
# Tranche Major Bob (3e badge) : Passe Bateau, Océane, CS01 Coupe (à apprendre puis à
# utiliser par les menus), énigme des poubelles, Major Bob. Même recette que la tranche
# Ondine, avec le DAgger corrigé. Attend la fin de student_fixed_dagger.sh, et part de
# son meilleur modèle (misty-fix1 ou misty-fix2, graines 600-631).
#   scripts/student_surge.sh runs/logs/student_fixed.log
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
until grep -q "=== FIN" "$1" 2>/dev/null; do sleep 30; done
PY=(.venv/bin/python -m pokeblue.cli)
D=data/student
R=runs/student
REC=(--stop-at beat_lt_surge --max-steps 45000)
EVAL=(--stop-at beat_lt_surge --max-steps 60000 --stall-steps 25000)
val="32-39,232-239,532-539"
step() { echo "=== $1 ($(date +%H:%M))"; }

model=$(.venv/bin/python - <<'EOF'
import json, pathlib
def won(name):
    p = pathlib.Path(f"logs/eval/student/{name}.json")
    return sum(g["success"] for g in json.loads(p.read_text())) if p.exists() else -1
best = max(("misty-dag4", "misty-fix1", "misty-fix2"), key=won)
print(f"runs/student/{best}/model.pt")
EOF
)
step "départ : $model"

train_eval() {   # nom époques
    "${PY[@]}" student-train "${data[@]}" --train-seeds "$seeds" --val-seeds "$val" \
        --epochs "$2" --init "$model" --out "$R/$1" 2>&1 | grep -E "^époque $2 |imitation|Error"
    model="$R/$1/model.pt"
    "${PY[@]}" student-eval --model "$model" "${EVAL[@]}" --seeds 600-631 \
        --out "logs/eval/student/$1.json" 2>&1 | grep -E "parties|jalons|Error"
}

step "professeur : 40 parties jusqu'à Major Bob"
"${PY[@]}" student-record --seeds 500-539 "${REC[@]}" --out $D/surge 2>&1 \
    | grep -E "parties atteignent|Error"
data=(--data $D/brock2 --data $D/misty --data $D/surge)
for d in $D/brock2-dag* $D/misty-dag* $D/misty-mem-dag* $D/misty-fix*; do data+=(--data "$d"); done
seeds="0-31,40-135,200-231,240-455,500-531"
step "imitation"
train_eval surge-bc 5

round=1
for beta in 0.5 0.0 0.0; do
    first=$((540 + 24 * (round - 1))); last=$((first + 23))
    # 600-631 sont les parties d'évaluation : le 3e tour saute à 900.
    if ((last >= 600)); then first=900; last=923; fi
    step "DAgger $round (beta $beta, graines $first-$last)"
    "${PY[@]}" student-record --seeds "$first-$last" "${REC[@]}" --student "$model" \
        --beta "$beta" --out "$D/surge-dag$round" 2>&1 | grep -E "parties atteignent|Error"
    data+=(--data "$D/surge-dag$round"); seeds="$seeds,$first-$last"
    train_eval "surge-dag$round" 5
    round=$((round + 1))
done
step "contrôle du dernier modèle sur parties vierges"
"${PY[@]}" student-eval --model "$model" "${EVAL[@]}" --seeds 800-831 \
    --out "logs/eval/student/surge-dag3-fresh.json" 2>&1 | grep -E "parties|jalons|Error"
step "FIN"
