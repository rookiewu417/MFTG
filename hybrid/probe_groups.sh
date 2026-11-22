#!/bin/bash
# CPU only: does the factor gain come from data the model does not see? Groups from factor_groups.py
# (panel/groups/keep_{daily,intra,ext,mkt}.txt).
#   1. linear probe per group (lin_probe.py) -> runs/mftg/hybrid/lin_<group>, linked into the evaluation tree
#   2. sig_eval: each probe alone and added to CAND-C (ref CAND-C), and added to B = CAND-C + hF278_9 (ref B)
#   3. attrib.py: how much of hF278_9's increment over CAND-C each group spans (cross-fitted)
# usage: bash hybrid/probe_groups.sh
set -e
cd $HOME/projects/MFTG
W=${W:-$PWD/build/hybrid}; PF=${PF:-$HOME/projects}/MFTG; PY="${PY:-python} -W ignore"
GR="ext intra daily mkt"
for g in $GR; do
  echo "== probe $g $(date '+%T')"
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 $PY hybrid/lin_probe.py --keep $W/panel/groups/keep_$g.txt --name lin_$g --jobs 16 | grep -E "accumulated|2026H2X val"
  rsync -a runs/mftg/hybrid/lin_$g $PF/runs/mftg/hybrid/
  [ -e $PF/runs/mftg/e2e/lin_$g ] || ln -s ../hybrid/lin_$g $PF/runs/mftg/e2e/lin_$g
done
cd $PF; export MFTG_OUT=$PF/build OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
M=_merge; E=e2e; C="$M/dDMV9+$M/H256_6+$M/fVOL9"; B="$C+$M/hF278_9"
S1="CAND-C=$C m_linR660=$E/linR660 A_linR660=$C+$E/linR660"; S2="B=$B"
for g in $GR; do S1="$S1 m_lin_$g=$E/lin_$g A_lin_$g=$C+$E/lin_$g"; S2="$S2 B+lin_$g=$B+$E/lin_$g m_lin_$g=$E/lin_$g"; done
echo "== sig_eval ref CAND-C $(date '+%T')"; $PY mftg/sig_eval.py --out $W/sig_grp --jobs 12 $S1 | sed -n '/== summary/,/== deciles/p;/== incr/,/== IC by block/p'
echo "== sig_eval ref B $(date '+%T')"; $PY mftg/sig_eval.py --out $W/sig_grpB --jobs 12 $S2 | sed -n '/== summary/,/== deciles/p;/== incr/,/== IC by block/p'
echo "== attrib hF278_9 $(date '+%T')"; $PY $HOME/projects/MFTG/hybrid/attrib.py --target $M/hF278_9 --ref $C --out $W/attrib_hF278_9
echo "== probe_groups done $(date '+%T')"
