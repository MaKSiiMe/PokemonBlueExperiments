#!/usr/bin/env bash
# Entraînement long depuis WSL : garde Windows éveillé pendant le run et reprend
# automatiquement depuis le dernier modèle si le run existe déjà.
#
#   scripts/train_overnight.sh [config] [options de `pokeblue train battle`]
#   scripts/train_overnight.sh configs/train/battle.yaml --total-timesteps 3000000
#
# WSL ne retient pas Windows éveillé, et Windows Update peut redémarrer hors des
# heures d'activité (piège « Veille Windows et calculs longs dans WSL » du coffre) :
# PC sur secteur, run fini avant la fenêtre de redémarrage. Tout est écrit dans
# runs/ (jamais /tmp, vidé au redémarrage de WSL) ; relancer le script reprend le run.
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=${1:-configs/train/battle.yaml}
[[ $# -gt 0 ]] && shift
mkdir -p runs/logs
LOG="runs/logs/train-$(date +%Y%m%d-%H%M%S).log"

PS_SCRIPT=$(cat <<'EOF'
$sig = '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
$k = Add-Type -MemberDefinition $sig -Name KeepAwake -Namespace PokeBlue -PassThru
while ($true) { [void]$k::SetThreadExecutionState(2147483649); Start-Sleep 60 }
EOF
)
if command -v powershell.exe >/dev/null 2>&1; then
    ENCODED=$(printf '%s' "$PS_SCRIPT" | iconv -t UTF-16LE | base64 -w0)
    powershell.exe -NoProfile -EncodedCommand "$ENCODED" >/dev/null 2>&1 &
    AWAKE=$!
    trap 'kill "$AWAKE" 2>/dev/null || true' EXIT
    echo "Windows gardé éveillé (pid $AWAKE) ; journal : $LOG"
fi

PYTHONPATH=src .venv/bin/python -m pokeblue.cli train battle --config "$CONFIG" --resume auto "$@" 2>&1 | tee "$LOG"
