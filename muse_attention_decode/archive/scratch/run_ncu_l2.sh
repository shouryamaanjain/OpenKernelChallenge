#!/bin/bash
cd /work/muse_attention_decode/scratch
M=gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,lts__t_requests_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_read.sum,lts__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum
for c in "7 attn8g3" "1 attn_kernel" "8 attn8g3" "10 attn8g_kernel"; do
  set -- $c
  echo "== case $1 ($2)"
  timeout 600 ncu --kernel-name regex:$2 --launch-skip 2 --launch-count 1 --metrics $M python ncu_one.py ../sub_v262b.py $1 2>&1 | grep -v '^==PROF==' | grep -E 'gpu__|dram__|lts__'
done
echo DONE
