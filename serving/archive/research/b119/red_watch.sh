#!/usr/bin/env bash
# b119: watch the ladder's status lines; append a line starting with RED for any that shows a failure.
F=/home/ubuntu/okc-work/serving/rig/logs/chain-pl.status
tail -n 0 -F $F | while IFS= read -r line; do
  [[ $line == b119-* ]] || continue
  if python3 /home/ubuntu/okc-work/serving/research/b119/red_check.py <<< "$line"; then
    echo "RED b119: $(cut -c1-300 <<< "$line") $(date -u +%T)" >> $F
  fi
done
