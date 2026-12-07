#!/bin/zsh
# Both streams through the pipeline incl. RC-TAD (local shape); separate output dirs (decoder_<c>_dev<d>).
cd ~/af66_work/scripts
P=~/.venvs/af66/bin/python
for pair in shdb:iridia cpsc:iridia iridia:ltafdb ltafdb:iridia afdb:iridia; do
  c=${pair%%:*}
  [ -f ~/af66_work/runs/decoder_${c}_dev${pair##*:}/.done_full ] && continue
  AF66_DEV="$pair" $P -W ignore run_decoders.py --dataset $c --streams ecgfounder,rr_hgb --reps 1000 --valid-reps 200 \
    && touch ~/af66_work/runs/decoder_${c}_dev${pair##*:}/.done_full
done
echo CHAIN_FULL_DONE $(date)
