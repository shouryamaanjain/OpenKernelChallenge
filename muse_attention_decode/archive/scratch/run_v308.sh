#!/bin/bash
cd /work && timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v308.py --no-bench 2>&1 | grep -cE "test PASS"
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v308.py 0,2 2>&1 | cut -c1-90
for v in v294 v308; do echo "== $v"; flock /work/.gpu.lock timeout 900 ncu --cache-control all --clock-control none -k regex:attn --launch-skip 2 --launch-count 1 --metrics smsp__inst_executed.sum,gpu__time_duration.sum,sm__icc_requests_lookup_miss.sum,smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio,smsp__average_warps_issue_stalled_imc_miss_per_issue_active.ratio,smsp__average_warps_issue_stalled_wait_per_issue_active.ratio,smsp__average_warps_issue_stalled_selected_per_issue_active.ratio,smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio python scratch/icache/ncu_d1s.py sub_$v.py 0 2>&1 | grep -E "ratio|sum" | sed 's/smsp__average_warps_issue_stalled_//; s/_per_issue_active.ratio//'; done
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 0,0,0,0 sub_v294.py sub_v308.py 2>&1 | grep -v Warn | tail -4
flock /work/.gpu.lock timeout 900 python scratch/icache/ic.py 0 sub_v308.py 9 2>&1 | grep -v Warn | tail -1
flock /work/.gpu.lock timeout 900 python scratch/icache/ic.py 0 sub_v294.py 9 2>&1 | grep -v Warn | tail -1
echo DONE
