#!/bin/bash
# Hybrid runs, all on one GPU in parallel.
# Every run: dDMV member setup (Daily-Neu + --demean 1 --vol_label 20), 3 seeds, 10 blocks, training from 2020-04
# (mach starts 2020-01-02; 60-day look-back must be inside the factor history).
# Batch 1 (2026-11-01): factors appended to every day of the daily GRU input (--xmode 0)
#   hDMV      control: no factors, same training start -> isolates the factor effect
#   hX660d2   + 660 mach factors, factor dropout 0.2
#   hX660     + 660 mach factors
# Batch 2: separate factor branch (--xmode 1): day-t factors -> MLP -> added to the GRU state, zero-initialised output,
#          so every run starts as the plain dDMV model and the bar path is left as it was
#   hF660     660 factors
#   hF660d3   660 factors, factor dropout 0.3
#   hF278     278 factors (|rho| < 0.5 de-duplication, keep_r05.txt)
#   hF660s    660 factors, factor-branch learning rate x0.2 (bar path learns first)
# Batch 3: hF278 as the main version (no 2026H2 block: same fit as 2026H2X)
#   hF278_s2 / hF278_s3   more seeds (101,202,303 / 505,606,707, as dDMV_s2 / dDMV_s3) -> 9-seed hF278 against dDMV9
#   hF278L    training from the start of the data like dDMV (factors are 0 before 2020): longer history for the bar path
# Batch 4: the intraday member with factors: fVOL setup (daily + 5-min bars + order flow, --vol_label 20, no --demean)
#          + the hF278 factor branch; data intra.npy / flow.npy taken from the local build (same files fVOL9 was trained on)
#   hFV278    seeds 7,11,42 (compare with e2e/fVOLf, same seeds)
#   hFV278_s2 seeds 101,202,303
# Batch 5: hF278 setup with factors grouped by source data (hybrid/factor_groups.py, keep_ext.txt / keep_mkt.txt)
#   hFext     128 factors that use non-market data (statements, valuation, money flow, margin, northbound, ...)
#   hFmkt     532 factors built from market data only (daily bars + intraday snapshots / minute bars)
# Batch 6: hFVext = the intraday member (hFV278 setup) with only the 128 non-market factors
# usage: bash run_adl.sh name [name ...]
#   HELP_BLOCKS=2022H2,2023H2 [HELP_TAG=2] bash run_adl.sh name ...   -> helper process per run that claims and trains only those blocks (log <name>_h<TAG>.log)
R=${R:-$HOME/mftg}; P=${PY:-python}
cd $R/code && mkdir -p $R/logs
COMMON="--data $R/data --out $R/runs --blocks 2022H2,2023H1,2023H2,2024H1,2024H2,2025H1,2025H2,2026H1,2026H2,2026H2X \
 --refit 1 --neutral 1 --no_intra 1 --hidden 128 --seeds 7,11,42 --vol_label 20 --demean 1 --train_start 20200401"
F="--extra 1 --extra_file extra_h660.npy"
F278="$F --xmode 1 --extra_keep $R/data/keep_r05.txt --blocks 2022H2,2023H1,2023H2,2024H1,2024H2,2025H1,2025H2,2026H1,2026H2X"
declare -A X=(
  [hF278_s2]="$F278 --seeds 101,202,303"
  [hF278_s3]="$F278 --seeds 505,606,707"
  [hF278L]="$F278 --train_start 0"
  [hFV278]="$F278 --no_intra 0 --demean 0 --flow 1"
  [hFV278_s2]="$F278 --no_intra 0 --demean 0 --flow 1 --seeds 101,202,303"
  [hFext]="$F278 --extra_keep $R/data/keep_ext.txt"
  [hFmkt]="$F278 --extra_keep $R/data/keep_mkt.txt"
  [hFVext]="$F278 --no_intra 0 --demean 0 --flow 1 --extra_keep $R/data/keep_ext.txt"
  [hDMV]=""
  [hX660d2]="$F --xdrop 0.2"
  [hX660]="$F"
  [hF660]="$F --xmode 1"
  [hF660d3]="$F --xmode 1 --xdrop 0.3"
  [hF278]="$F --xmode 1 --extra_keep $R/data/keep_r05.txt"
  [hF660s]="$F --xmode 1 --xlr 0.2"
)
[ $# -eq 0 ] && { echo "usage: run_adl.sh name [name ...]  (${!X[*]})"; exit 1; }
for n in "$@"; do
  [ -z "${X[$n]+x}" ] && { echo "unknown run $n"; exit 1; }
  if [ -n "$HELP_BLOCKS" ]; then     # helper next to the running job: claims these blocks, factors kept in host memory
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 setsid nohup $P train_mftg.py --name $n $COMMON ${X[$n]} --blocks $HELP_BLOCKS --claim 1 --extra_cpu 1 > $R/logs/${n}_h${HELP_TAG}.log 2>&1 < /dev/null &   # 1 thread: the container has 22 cores
  else
    setsid nohup $P train_mftg.py --name $n $COMMON ${X[$n]} > $R/logs/$n.log 2>&1 < /dev/null &
  fi
  echo "started $n pid $!"
done
