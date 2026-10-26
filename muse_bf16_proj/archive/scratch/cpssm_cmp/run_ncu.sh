#!/bin/bash
# ncu cross-check of theirs vs rd17 vs hybrids (pooler m=16), all under one GPU-lock acquisition.
# usage (host): docker exec --privileged okc bash /work/muse_bf16_proj/scratch/cpssm_cmp/run_ncu.sh
cd /work/muse_bf16_proj/scratch/cpssm_cmp
mkdir -p ncu
M=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sectors_srcunit_tex_op_read.sum,l1tex__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__inst_executed.sum,launch__registers_per_thread,launch__grid_size,launch__block_size,launch__occupancy_limit_registers
exec 9>/work/.gpu.lock
flock 9
for cfg in "pooler theirs" "pooler rd17" "pooler x8_rd17nobrk" "pooler x3_ku16"; do
  set -- $cfg
  timeout 300 ncu --kernel-name regex:'^(kern|dd_cap2_b_cpssm_gemv)$' --launch-skip 2 --launch-count 1 --clock-control none \
      --cache-control all --metrics $M --csv --page raw python3 ncu_one.py $1 $2 > ncu/$1_$2.csv 2>&1
done
flock -u 9
