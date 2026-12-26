#!/usr/bin/env bash
# Évaluation solide de la nuit : Ligue enchaînée sur 120 équipes (graines 400-519,
# jamais vues), réglage B (niveau 65, 6 Pokémon, Guérisons), script et modèles.
# Attend « === FIN » dans le journal donné.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
until grep -q "=== FIN" "$1" 2>/dev/null; do sleep 30; done
mkdir -p logs/eval/night
B=(--seeds 400-519 --workers 8 --team-level 65 --team-size 6 --bag FULL_RESTORE:5,HYPER_POTION:10)
for spec in scripted runs/night/night-long/best.zip runs/night/pilot-rev/best.zip runs/night/pilot-bcv/best.zip; do
    name=$(basename "$(dirname "$spec")"); [[ $spec == scripted ]] && name=scripted
    echo "=== $name ($(date +%H:%M))"
    .venv/bin/python -m pokeblue.cli league-bench --policy "$spec" "${B[@]}" \
        --out "logs/eval/night/robust-$name.json" 2>&1 | grep "Ligues"
done
echo "=== FIN ($(date +%H:%M))"
