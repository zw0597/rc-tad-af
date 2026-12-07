#!/bin/zsh
# Resumable: download .atr/.hea for all 11,000 Icentia11k patients in blocks of 250 patients.
# Network errors (SSL EOF, DNS) fail a block; up to 6 passes retry the missing blocks; exit 1 if any remain
# so launchd (KeepAlive SuccessfulExit=false) restarts later.
D=${AF_DATA_ROOT:-$HOME/af_data}/data/raw/icentia11k_ann
for pass in 1 2 3 4 5 6; do
  miss=0
  for a in $(seq 0 250 10750); do
    b=$((a+250)); flag=$D/.done_${a}
    [ -f $flag ] && continue
    ~/.venvs/af66/bin/python -W ignore $HOME/af66_work/npjdm/s3_icentia.py $D $a $b && touch $flag || { miss=1; sleep 60; }
  done
  [ $miss = 0 ] && { echo ALL_BLOCKS_DONE $(date); exit 0; }
done
echo BLOCKS_MISSING $(ls -a $D | grep -c done_) $(date); exit 1
