#!/bin/bash
# Rebuild the Colab upload bundles from the symlink packs:
#   build/mftg/e2e_pack/e2e       (daily + intraday)  -> build/mftg/upload_e2e/e2e.tgz.partNNN
#   build/mftg/e2e_daily_pack/e2e (daily only)        -> build/mftg/upload_e2e_daily/e2e.tgz.partNNN
#   build/mftg/flow.npy / flow_x.npy / lob.npy (`pack.sh flow flowx lob`) -> build/mftg/upload_{flow,flowx,lob}/<name>.tgz.partNNN
# Parts are 60 MiB; driver_mftg.py unpacks them into /content/e2e.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../build/mftg"
for k in ${@:-e2e e2e_daily}; do
  out=upload_$k; tmp=$out.tmp
  rm -rf $tmp && mkdir $tmp
  case $k in
    flow)  tar -czf - flow.npy | split -b 60M -d -a 3 - $tmp/flow.tgz.part ;;
    flowx) tar -czf - flow_x.npy | split -b 60M -d -a 3 - $tmp/flowx.tgz.part ;;
    lob)   tar -czf - lob.npy | split -b 60M -d -a 3 - $tmp/lob.tgz.part ;;
    *)     tar -czhf - -C ${k}_pack e2e | split -b 60M -d -a 3 - $tmp/e2e.tgz.part ;;
  esac
  rm -rf $out && mv $tmp $out
  echo "$out: $(ls $out | wc -l) parts, $(du -sh $out | cut -f1)"
done
