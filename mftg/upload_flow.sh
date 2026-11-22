#!/bin/bash
# usage: SES=<session> [X=x | B=lob] mftg/upload_flow.sh   -> uploads train_mftg.py and build/mftg/upload_$B (mftg/pack.sh flow / flowx / lob)
. "$(dirname "$(readlink -f "$0")")/../colab/env.sh"; S=$SCRATCH
cd $MFTG_ROOT
colab upload -s $SES mftg/train_mftg.py /content/code/train_mftg.py 2>&1 | grep -i fail
B=${B:-flow$X}
for p in build/mftg/upload_$B/$B.tgz.part*; do
  for try in 1 2 3 4 5; do
    if colab upload -s $SES $p /content/up/$(basename $p) 2>&1 | grep -q Uploaded; then echo "ok $(basename $p) $(date +%T)"; break; fi
    echo "retry $try $(basename $p)"; sleep 5
  done
done
M=${B^^}_DONE; echo done > $S/$M; colab upload -s $SES $S/$M /content/up/$M 2>&1 | grep -i upload; echo ${M}_UPLOADED
