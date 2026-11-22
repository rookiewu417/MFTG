#!/bin/bash
# usage: [LINE=mftg] colab/vps_pull.sh SES   -> download what vps_watch.sh put in Google Drive (MFTG/SES/) into runs/$LINE/,
# copy its logs/status from the VPS into build/keeper/SES/ and show the last log lines
. "$(dirname "$(readlink -f "$0")")/env.sh"
SES=$1; [ -n "$SES" ] || { echo "usage: colab/vps_pull.sh SES"; exit 1; }
$COLAB_PY $MFTG_ROOT/colab/drive_sync.py pull MFTG/$SES $MFTG_ROOT/runs/$LINE/
mkdir -p $K/$SES; rsync -a vps:mftg_colab/$SES/{watch.log,keeper.log,status.json,failed.txt,uploaded.txt} $K/$SES/ 2>/dev/null
tail -3 $K/$SES/watch.log
