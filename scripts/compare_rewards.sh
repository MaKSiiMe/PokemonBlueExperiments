#!/usr/bin/env bash
# Comparaison des récompenses du combat (configs/train/compare, voir
# scripts/gen_compare_configs.py) : 8 entraînements de 75 000 décisions, puis pour
# chaque modèle 8 parties complètes jusqu'à Ondine (graines 60-67, Bulbizarre).
# Reprend là où il s'est arrêté si on le relance.   Durée : ~2 h 30 sur le Legion.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=(.venv/bin/python -m pokeblue.cli)
export PYTHONPATH=src
mkdir -p runs/compare logs/eval/compare

for cfg in configs/train/compare/*.yaml; do
    name=$(basename "$cfg" .yaml)
    if [[ -f runs/compare/cmp-$name/latest.zip ]]; then echo "déjà fait : $name"; continue; fi
    echo "=== entraînement $name ($(date +%H:%M))"
    # Référence scriptée commune aux runs de mêmes poids (v2 et v2-norm, v3 et v3-bc).
    group=${name%%-*}; ref=$(ls runs/compare/cmp-"$group"*/baseline_bench.json 2>/dev/null | head -1 || true)
    if [[ -n "$ref" ]]; then mkdir -p "runs/compare/cmp-$name" && cp --update=none "$ref" "runs/compare/cmp-$name/"; fi
    "${PY[@]}" train battle --config "$cfg" > "runs/compare/$name.log" 2>&1
    grep -E "^\[banc|^  all|^  trainer|imitation :" "runs/compare/$name.log" || true
done

echo "=== parties complètes jusqu'à Ondine ($(date +%H:%M))"
EVAL=(eval --runs 8 --first-seed 60 --workers 6 --max-steps 30000 --stop-at beat_misty)
if [[ ! -f logs/eval/compare/baseline/report.json ]]; then
    "${PY[@]}" "${EVAL[@]}" --out logs/eval/compare/baseline > /dev/null 2>&1
fi
for model in runs/compare/cmp-*/latest.zip; do
    name=$(basename "$(dirname "$model")")
    [[ -f logs/eval/compare/$name/report.json ]] && continue
    "${PY[@]}" "${EVAL[@]}" --battle-policy "$model" --out "logs/eval/compare/$name" > /dev/null 2>&1
done
echo "=== FIN ($(date +%H:%M))"
