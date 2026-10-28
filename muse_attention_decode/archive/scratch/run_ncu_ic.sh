#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 ncu --cache-control all --clock-control none -k regex:attn --launch-skip 2 --launch-count 1 \
  --metrics sm__icc_requests_lookup_hit.sum,sm__icc_requests_lookup_miss.sum,smsp__pcsamp_warps_issue_stalled_no_instructions.sum,smsp__pcsamp_sample_count.sum,gpu__time_duration.sum,smsp__inst_executed.sum \
  python scratch/icache/ncu_d1s.py sub_v276.py 0 2>&1 | grep -E "attn|icc|no_instr|sample_count|duration|inst_executed|ERR|rror" | head -30
echo DONE
