#!/bin/bash
# pooler m=32 mq base (256) vs ROT (524544) at reduced grids and the full grid; o m=32 131328 vs ROT 655616
cd /work/muse_bf16_proj
for c in "('mq', 4, 1, 8, 2, 8, 1, 256)" "('mq', 4, 1, 8, 2, 8, 1, 524544)"; do
  M=32 timeout 900 python scratch/runs34/percta.py scratch/runs34/exprot.py pooler 8192 "$c" 1024 2048 4096 2>&1 | grep -E "N=|rror|Traceback" | cut -c1-120
done
for c in "('mq', 4, 1, 4, 2, 4, 1, 131328)" "('mq', 4, 1, 4, 2, 4, 1, 655616)"; do
  M=32 timeout 900 python scratch/runs34/percta.py scratch/runs34/exprot.py o 1024 "$c" 2048 4096 8192 2>&1 | grep -E "N=|rror|Traceback" | cut -c1-120
done
echo PERCTA_DONE
