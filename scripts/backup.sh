#!/usr/bin/env bash
# Copie vers une autre machine ce que git ne garde pas et que le code ne sait pas refaire :
# parties, modèles, évaluations, sauvegardes de combats, figures. Relançable : seul ce qui a
# changé part, et rien n'est jamais effacé à l'arrivée (pas de --delete).
#   BACKUP_DEST=<hôte>:<dossier> scripts/backup.sh [--dry-run]
# Exclus : la ROM, et les parties v2 à v4 (mêmes parties que v5, dans d'anciens formats).
set -euo pipefail
: "${BACKUP_DEST:?définir BACKUP_DEST=<hôte>:<dossier>}"
cd "${POKEBLUE_ROOT:-$(dirname "$0")/..}"
sources=()
for path in data runs logs/eval figures states; do [ -e "$path" ] && sources+=("$path/"); done
rsync -aR --partial --stats --exclude='/data/student/v[234]/' --exclude='*.gb' --exclude='*.gb.ram' \
    --exclude='__pycache__/' "$@" "${sources[@]}" "$BACKUP_DEST/"
