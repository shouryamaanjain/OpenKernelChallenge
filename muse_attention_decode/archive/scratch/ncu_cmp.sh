#!/bin/bash
# usage: ncu_cmp.sh impl case kernel_regex
cd /work/muse_attention_decode/scratch
timeout 900 ncu --kernel-name regex:$3 --launch-skip 2 --launch-count 1 --metrics gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,lts__t_requests_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_requests_srcunit_tex_op_red.sum,lts__t_requests_srcunit_tex_op_atom.sum,sm__warps_active.avg.pct_of_peak_sustained_active,launch__grid_size,launch__occupancy_limit_shared_mem,launch__shared_mem_per_block_dynamic,sm__cycles_active.avg python ncu_one.py $1 $2 2>&1 | grep -v '^==PROF==' | grep -E 'attn|gpu__|dram__|lts__|sm__|launch__'
