#!/usr/bin/env bash
# File d'entraînements de nuit : attend « === FIN » dans un journal, puis entraîne
# chaque config (configs/train/<nom>.yaml) et la juge sur la Ligue enchaînée
# (réglages A : niveau 60, 1-4 Pokémon ; B : niveau 65, 6 Pokémon, Guérisons).
#   scripts/night_queue.sh runs/logs/night_pilot_rev.log pilot-bcv [autre…]
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=(.venv/bin/python -m pokeblue.cli)
wait_log=$1; shift
until grep -q "=== FIN" "$wait_log" 2>/dev/null; do sleep 30; done
mkdir -p runs/night logs/eval/night
for name in "$@"; do
    echo "=== $name ($(date +%H:%M))"
    "${PY[@]}" train battle --config "configs/train/$name.yaml" > "runs/night/$name.log" 2>&1
    grep -E "^\[|^  all|imitation :" "runs/night/$name.log"
    model="runs/night/$name/best.zip"
    echo "=== Ligue enchaînée $name ($(date +%H:%M))"
    "${PY[@]}" league-bench --policy "$model" --seeds 300-339 --workers 6 \
        --out "logs/eval/night/$name-A.json" 2>&1 | grep -A1 "best.zip" | tail -1
    "${PY[@]}" league-bench --policy "$model" --seeds 300-339 --workers 6 --team-level 65 \
        --team-size 6 --bag FULL_RESTORE:5,HYPER_POTION:10 \
        --out "logs/eval/night/$name-B.json" 2>&1 | grep -A1 "best.zip" | tail -1
done
echo "=== FIN ($(date +%H:%M))"
