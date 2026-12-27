#!/usr/bin/env bash
# Copie vers une autre machine ce que git ne garde pas et que le code ne sait pas refaire :
# parties, modèles, évaluations, sauvegardes de combats, figures. Relançable : seul ce qui a
# changé (taille ou date) part, et rien n'est jamais effacé à l'arrivée.
#   BACKUP_DEST=<hôte>:<dossier> scripts/backup.sh            copie
#   BACKUP_DEST=<hôte>:<dossier> scripts/backup.sh --dry-run  liste seulement
#   BACKUP_DEST=<hôte>:<dossier> scripts/backup.sh --check    compare les empreintes SHA-256
# tar sur ssh : rien à installer sur l'autre machine (rsync n'y est pas toujours).
# Exclus : la ROM, et les parties v2 à v4 (mêmes parties que v5, dans d'anciens formats).
set -euo pipefail
: "${BACKUP_DEST:?définir BACKUP_DEST=<hôte>:<dossier>}"
host=${BACKUP_DEST%%:*} folder=${BACKUP_DEST#*:} mode=${1:-copy}
cd "${POKEBLUE_ROOT:-$(dirname "$0")/..}"
work=$(mktemp -d); trap 'rm -r "$work"' EXIT
export LC_ALL=C

sources=()
for path in data runs logs/eval figures states; do [ -e "$path" ] && sources+=("$path/"); done
find "${sources[@]}" \( -path 'data/student/v[234]' -o -name __pycache__ \) -prune -o \
    -type f ! -name '*.gb' ! -name '*.gb.ram' -printf '%p\t%s\t%Ts\n' | sed 's#//*#/#g' | sort > "$work/here"

if [ "$mode" = --check ]; then
    cut -f1 "$work/here" | tr '\n' '\0' | xargs -0 sha256sum | sort > "$work/sums"
    ssh "$host" "cd '$folder' && sha256sum --quiet -c -" < "$work/sums"
    echo "$(wc -l < "$work/sums") fichiers identiques des deux côtés"
    exit
fi

ssh "$host" "mkdir -p -m 700 '$folder' && cd '$folder' && find . -type f -printf '%P\t%s\t%Ts\n'" | sort > "$work/there"
comm -23 "$work/here" "$work/there" > "$work/todo"
echo "$(wc -l < "$work/here") fichiers, $(wc -l < "$work/todo") à envoyer ($(awk -F'\t' '{n += $2} END {printf "%.0f", n / 1e6}' "$work/todo") Mo)"
[ "$mode" = --dry-run ] || [ ! -s "$work/todo" ] || \
    cut -f1 "$work/todo" | tr '\n' '\0' | tar -c --null -T - | ssh "$host" "tar -x -C '$folder'"
