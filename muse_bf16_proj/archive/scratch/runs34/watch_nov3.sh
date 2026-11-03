#!/bin/bash
# print each tonight's run as it finishes (status line + loads), until all are done
cd /home/ubuntu/okc-work/muse_bf16_proj
names="probe_tl128_c exp49_s v154_s v155_s v157_s v159_s v156_s v158_s v160_s v161_s v162_s"
declare -A seen
while true; do
  left=0
  for n in $names; do
    f=scratch/runs31/$n.txt
    if [ -s $f ] && [ -z "${seen[$n]}" ]; then
      seen[$n]=1
      echo "== $n $(date -u +%T): $(head -1 $f)"
      grep -E "^LOAD|\[diag\]" $f | sed 's/^/   /'
    fi
    [ -z "${seen[$n]}" ] && left=$((left+1))
  done
  [ $left -eq 0 ] && { echo ALL_DONE; break; }
  sleep 30
done
