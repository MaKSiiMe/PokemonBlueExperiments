#!/usr/bin/env bash
# Pilote « attaques révélées » : attend la fin de night_pilot.sh, entraîne pilot-rev,
# puis Ligue enchaînée (réglages A et B), comme les deux autres pilotes.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=(.venv/bin/python -m pokeblue.cli)
until grep -q "=== FIN" runs/logs/night_pilot.log 2>/dev/null; do sleep 30; done
echo "=== pilot-rev ($(date +%H:%M))"
"${PY[@]}" train battle --config configs/train/pilot-rev.yaml > runs/night/pilot-rev.log 2>&1
grep -E "^\[|^  all|imitation :" runs/night/pilot-rev.log
model=runs/night/pilot-rev/best.zip
echo "=== Ligue enchaînée pilot-rev ($(date +%H:%M))"
"${PY[@]}" league-bench --policy "$model" --seeds 300-339 --workers 6 \
    --out logs/eval/night/pilot-rev-A.json 2>&1 | grep -A1 "best.zip" | tail -1
"${PY[@]}" league-bench --policy "$model" --seeds 300-339 --workers 6 --team-level 65 \
    --team-size 6 --bag FULL_RESTORE:5,HYPER_POTION:10 \
    --out logs/eval/night/pilot-rev-B.json 2>&1 | grep -A1 "best.zip" | tail -1
echo "=== FIN ($(date +%H:%M))"
