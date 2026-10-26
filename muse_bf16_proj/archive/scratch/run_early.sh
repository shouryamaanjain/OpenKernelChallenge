#!/bin/bash
cd /work/muse_bf16_proj/scratch
L='#define WQ_LIST(X) X(128, 2, 2, 9, 5, 2, 1) X(32, 1, 2, 16, 8, 1, 4) X(32, 1, 1, 16, 8, 1, 4) X(16, 1, 1, 16, 8, 1, 4) X(16, 1, 2, 16, 8, 1, 4)\n'
S="pooler:32:32:1:2:16:8:0:1:4:1 o:32:32:1:1:16:8:0:1:4:1 o:16:16:1:1:16:8:0:1:4:1 unpooler:16:16:1:1:16:8:0:1:4:1 pooler:16:16:1:2:16:8:0:1:4:1 unpooler:128:128:2:2:9:5:0:2:1:1"
for e in 0 1 0 1; do
echo "=== EARLY=$e ==="
WQLOCKALL=1 WQNAME=wqe$e WQFLAGS="-DWQ_EARLY=$e" WQPRE="$L" timeout 600 python3 wqtest.py $S
done
