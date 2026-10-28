#!/bin/bash
cd /work/muse_attention_decode
python scratch/ptxas_warn.py sub_v310.py 2>&1 | grep -E "ILi1ELi3ELb[01]ELb0ELb0ELb0ELb1|ELb1ELb0ELb1E" | head -8
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v310.py 1,7 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 1,7,1,7 sub_v309.py sub_v310.py 2>&1 | grep -v Warn | tail -4
for v in v309 v310; do echo "== $v"; flock /work/.gpu.lock timeout 900 ncu --cache-control all --clock-control none -k regex:attn --launch-skip 2 --launch-count 1 --metrics smsp__inst_executed.sum,gpu__time_duration.sum,sm__icc_requests_lookup_miss.sum python scratch/icache/ncu_d1s.py sub_$v.py 1 2>&1 | grep -E "sum" ; done
echo DONE
