#!/bin/bash
# Training pack of the end-to-end members: <OUT>/mftg/e2e_pack/e2e, a directory of symlinks to the built arrays
# (OUT = $MFTG_OUT or build/mach; arrays from pixi run build-e2e):
#   axes.npz, univ / y5 / y10 / y20 / industry / log_circ_mv / index_member (shared/base), daily / intra / flow / styles (mftg)
# `pack.sh tgz` also writes 60 MiB tgz parts of the whole pack for Colab: <OUT>/mftg/upload_e2e/e2e.tgz.partNNN
# (train_mftg.py --unpack / driver_mftg.py extract them; flow.npy is inside, so --flow needs no separate upload).
set -euo pipefail
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
OUT=${MFTG_OUT:-$ROOT/build/mach}
P=$OUT/mftg/e2e_pack/e2e
rm -rf "$P" && mkdir -p "$P"
ln -s "$OUT/shared/axes.npz" "$P/"
for f in univ y5 y10 y20 industry log_circ_mv index_member; do ln -s "$OUT/shared/base/$f.npy" "$P/"; done
for f in daily intra flow styles; do ln -s "$OUT/mftg/$f.npy" "$P/"; done
echo "$P: $(ls "$P" | wc -l) files, $(du -shL "$P" | cut -f1)"
if [ "${1:-}" = tgz ]; then
  out=$OUT/mftg/upload_e2e; tmp=$out.tmp
  rm -rf "$tmp" && mkdir "$tmp"
  tar -czhf - -C "$OUT/mftg/e2e_pack" e2e | split -b 60M -d -a 3 - "$tmp/e2e.tgz.part"
  rm -rf "$out" && mv "$tmp" "$out"
  echo "$out: $(ls "$out" | wc -l) parts, $(du -sh "$out" | cut -f1)"
fi
