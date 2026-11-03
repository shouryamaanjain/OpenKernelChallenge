#!/bin/bash
# per-CTA rate sweep at 32 CTAs on the H100 (unpooler-shaped wq N=2048 K=4096; pooler-shaped mq N=1024 K=8192)
cd /work/muse_bf16_proj
P=scratch/runs34/percta.py
run() { timeout 600 python $P "$1" "$2" "$3" "$4" "$5" 2>&1 | grep -E "^N=|failed" | sed "s|^|$(basename $1 .py) |"; }
run scratch/runs34/sub_v150.py unpooler 4096 "('wq', 32, 1, 1, 16, 8, 1, 4, 1)" 2048
run scratch/runs34/sub_v150.py unpooler 4096 "('wq', 32, 1, 1, 12, 16, 1, 4, 1)" 2048
run scratch/runs33/exp40h.py unpooler 4096 "('wq', 32, 1, 1, 3, 16, 1, 4, 1, 0, 0, 0, 2)" 2048
run scratch/runs34/probe_m32diag.py unpooler 4096 "('wq', 32, 1, 1, 12, 12, 1, 4, 1, 0, 1)" 2048
run scratch/runs34/probe_m32diag.py unpooler 4096 "('wq', 32, 1, 1, 12, 12, 1, 4, 1, 0, 4)" 2048
run scratch/runs34/probe_m32diag.py unpooler 4096 "('wq', 32, 1, 1, 12, 12, 1, 4, 1, 0, 10)" 2048
run scratch/runs34/probe_m32diag.py pooler 8192 "('mq', 4, 1, 8, 2, 8, 1, 257)" 1024
run scratch/runs34/probe_m32diag.py pooler 8192 "('mq', 4, 1, 8, 2, 8, 1, 258)" 1024
run scratch/runs34/probe_m32diag.py pooler 8192 "('mq', 4, 1, 8, 2, 8, 1, 264)" 1024
run scratch/runs34/sub_v150.py pooler 8192 "('mq', 4, 1, 8, 4, 6, 1, 256)" 1024
echo "sweep done $(date -u +%T)"
