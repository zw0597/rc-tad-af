#!/bin/zsh
# Three-classifier pipeline (ecgfounder + rr_hgb + from-scratch CNN) on shdb/cpsc/afdb.
# CNN exists only for these cohorts, so the development cohort is taken within the set.
cd ~/af66_work/scripts
P=~/.venvs/af66/bin/python
[ -f ~/af66_work/runs/streams_afdb_3clf_hmm.parquet ] || $P -W ignore smooth_streams.py --datasets shdb,cpsc,afdb --tag 3clf || exit 1
for pair in shdb:cpsc cpsc:shdb afdb:shdb; do
  c=${pair%%:*}; d=${pair##*:}
  [ -f ~/af66_work/runs/decoder_${c}_3clf_dev${d}/.done_3clf ] && continue
  AF66_TAG=3clf AF66_DEV="$c:$d" $P -W ignore run_decoders.py --dataset $c \
    --streams ecgfounder,rr_hgb,cnn --reps 1000 --valid-reps 200 \
    && touch ~/af66_work/runs/decoder_${c}_3clf_dev${d}/.done_3clf
done
echo CHAIN_3CLF_DONE $(date)
