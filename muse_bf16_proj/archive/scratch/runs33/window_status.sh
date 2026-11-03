#!/bin/bash
# Nov 3 window: one line per launcher (its last log line) + which result files exist
cd /home/ubuntu/okc-work/muse_bf16_proj
for l in scratch/runs31/launch_nov3_1600.log scratch/runs32/launch_nov3_*.log scratch/runs33/launch_nov3_*.log; do
  [ -f "$l" ] && printf "%-48s %s\n" "$(basename $l .log)" "$(tail -1 $l | cut -c1-110)"
done
echo "results: $(ls scratch/runs31/{exp15b_chk,exp20_chk,exp21_chk,exp26_s,exp23_chk,exp24_chk,exp25_chk,pwbw_chk,pgap_chk,exp30_chk,exp31_chk,exp32_chk,exp34_chk,exp38s_s,pring_chk,exp39_chk}.txt 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')"
