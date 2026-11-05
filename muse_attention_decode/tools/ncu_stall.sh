#!/bin/bash
# usage: ncu_stall.sh impl case kernel_regex   -> average stall cycles per issued instruction, by reason
cd /work/muse_attention_decode/scratch
M=""
for r in long_scoreboard barrier membar wait math_pipe_throttle mio_throttle short_scoreboard sleeping not_selected selected dispatch_stall lg_throttle tex_throttle imc_miss no_instructions drain branch_resolving; do M="$M,smsp__average_warps_issue_stalled_${r}_per_issue_active.ratio"; done
M="${M#,}"
timeout 1500 ncu --kernel-name regex:$3 --launch-skip 2 --launch-count 1 --metrics $M python ncu_one.py $1 $2 2>&1 | grep -v '^==PROF==' | grep -E 'attn|stalled'
