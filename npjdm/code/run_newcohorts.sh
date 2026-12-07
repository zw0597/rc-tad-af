#!/bin/zsh
# Full RC-TAD pipeline (RR/HRV stream) on the new cohorts; shape transferred from IRIDIA-AF and from LTAFDB.
set -e
P=~/.venvs/af66/bin/python
cd ~/af66_work/npjdm
for c in shdb cpsc afdb; do
  [ -f ~/af66_work/runs/streams_$c.parquet ] || $P -W ignore streams_rr_npjdm.py $c
done
cd ~/af66_work/scripts
[ -f ~/af66_work/runs/streams_shdb_hmm.parquet ] || $P -W ignore smooth_streams.py --datasets shdb,cpsc,afdb
for dev in iridia ltafdb; do
  for c in shdb cpsc afdb; do
    AF66_DEV="$c:$dev" $P -W ignore run_decoders.py --dataset $c --streams rr_hgb --reps 1000 --valid-reps 200
  done
done
echo PIPELINE_DONE $(date)
