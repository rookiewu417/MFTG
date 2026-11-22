#!/bin/bash
# Signal-level evaluation of hybrid runs already in runs/mftg/hybrid/<name> (no portfolio step:
# the project judges models as factors, see TRACKS "信号口径重新评估").
#   1. copy them into the evaluation tree ($PF/MFTG/runs/mftg/hybrid/<name>), linked as runs/mftg/e2e/<name>
#   2. mftg/sig_eval.py: IC / neutral IC / deciles / decay / pools / increment over the reference (first spec = CAND-C)
#   3. mftg/sty_eval.py: 14-style exposure, IC after removing industry + styles (pure IC), FM pure factor return
# Ensembles: REF = CAND-C (dDMV9 + H256_6 + fVOL9); R3 = the same with the 3-seed dDMV (fair control for 3-seed hybrids);
#   R_<n> = dDMV9 replaced by <n>; A_<n> = CAND-C + <n> as a 4th member; m_<n> = <n> alone.
# usage: bash hybrid/eval_batch.sh TAG name [name ...]   -> $W/{sig,sty}_<TAG>/, log eval_<TAG>.log
TAG=$1; shift; NAMES="$@"
W=${W:-$PWD/build/hybrid}; PF=${PF:-$HOME/projects}; PY="${PY:-python} -W ignore"
M=_merge; E=e2e; OTH="$M/H256_6+$M/fVOL9"
exec > $W/eval_$TAG.log 2>&1
for n in $NAMES; do
  [ -d $HOME/projects/MFTG/runs/mftg/hybrid/$n ] || continue          # merged members (_merge/<n>) are linked by the caller
  rsync -aL $HOME/projects/MFTG/runs/mftg/hybrid/$n $PF/MFTG/runs/mftg/hybrid/
  [ -e $PF/MFTG/runs/mftg/e2e/$n ] || ln -s ../hybrid/$n $PF/MFTG/runs/mftg/e2e/$n
done
S="CAND-C=$M/dDMV9+$OTH R3=$E/dDMV+$OTH"
for n in $NAMES; do S="$S R_$n=$E/$n+$OTH A_$n=$M/dDMV9+$OTH+$E/$n"; done
S="$S m_dDMV9=$M/dDMV9 m_dDMV=$E/dDMV"; for n in $NAMES; do S="$S m_$n=$E/$n"; done
cd $PF/MFTG; export MFTG_OUT=$PWD/build OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "== sig_eval $(date '+%F %T')"; $PY mftg/sig_eval.py --out $W/sig_$TAG --jobs ${JOBS:-28} $S
echo "== sty_eval $(date '+%F %T')"; $PY mftg/sty_eval.py --out $W/sty_$TAG --jobs ${STY_JOBS:-10} $S
echo "== done $(date '+%F %T')"
