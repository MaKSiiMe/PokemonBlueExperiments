#!/usr/bin/env bash
# Pilote de la nuit : 2 entraînements sur la Ligue seule (avec et sans imitation),
# puis Ligue enchaînée sur 40 équipes, réglages A (niveau 60, 1-4 Pokémon) et B
# (niveau 65, 6 Pokémon, Guérisons). Comparer à logs/eval/night/t1-A.json et t1-B.json.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=(.venv/bin/python -m pokeblue.cli)
mkdir -p runs/night logs/eval/night
for name in pilot-bc pilot-nobc; do
    echo "=== $name ($(date +%H:%M))"
    "${PY[@]}" train battle --config "configs/train/$name.yaml" > "runs/night/$name.log" 2>&1
    grep -E "^\[|^  all|imitation :" "runs/night/$name.log"
done
for name in pilot-bc pilot-nobc; do
    model="runs/night/$name/best.zip"
    echo "=== Ligue enchaînée $name ($(date +%H:%M))"
    "${PY[@]}" league-bench --policy "$model" --seeds 300-339 --workers 6 \
        --out "logs/eval/night/$name-A.json" 2>&1 | grep -A1 "best.zip" | tail -1
    "${PY[@]}" league-bench --policy "$model" --seeds 300-339 --workers 6 --team-level 65 \
        --team-size 6 --bag FULL_RESTORE:5,HYPER_POTION:10 \
        --out "logs/eval/night/$name-B.json" 2>&1 | grep -A1 "best.zip" | tail -1
done
echo "=== FIN ($(date +%H:%M))"
