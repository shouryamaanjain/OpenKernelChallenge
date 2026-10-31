#!/bin/bash
cd /work/muse_bf16_proj
F=${1:-sub_v108mq.py}
echo "== tests"; timeout 1500 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |prepare|FAIL|rror|-> |\[tune\] (o|pooler|unpooler) m=(16|32)" | tail -40
echo "== candcheck o,pooler,unpooler"; ONLY=o,pooler,unpooler timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped|mq" | tail -30
echo "== nearcheck"; timeout 900 python scratch/pp/nearcheck.py $F pooler:20 pooler:12 o:31 o:17 o:9 unpooler:20 unpooler:12 unpooler:31 2>&1 | grep -E "PASS|FAIL|bad|rror" | tail -24
