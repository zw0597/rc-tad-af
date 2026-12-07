#!/bin/zsh
# Icentia scale study, resumable driver. Must be started from a Terminal-launched shell (the launchd agent
# cannot read ~/Documents: macOS TCC denies it, so the launchd version printed "waiting for download 0/44").
D=~/af66_work/npjdm/icentia_scale; A=${AF_DATA_ROOT:-$HOME/af_data}/data/raw/icentia11k_ann
P=~/.venvs/af66/bin/python
cd $D
while :; do
  n=$(ls -a $A | grep -c '^\.done_')
  $P -W ignore build_blocks.py
  if [ $n -ge 44 ] && [ $(ls blocks | wc -l) -ge 44 ]; then break; fi
  echo "waiting: $n/44 download blocks, $(ls blocks | wc -l)/44 window tables $(date)"
  sleep 300
done
echo BUILD_DONE $(date)
[ -f transitions.json ] || $P -W ignore stream_counts.py train || exit 1
$P -W ignore stream_counts.py counts || exit 1
[ $(ls counts | wc -l) -lt 44 ] && { echo COUNTS_INCOMPLETE; exit 1; }
[ -f results/prevalence.csv ] || $P -W ignore scale_study.py > scale_study.log 2>&1 || exit 1
echo ICENTIA_SCALE_DONE $(date)
