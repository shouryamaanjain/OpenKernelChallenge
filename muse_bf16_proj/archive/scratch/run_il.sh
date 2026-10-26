#!/bin/bash
cd /work/muse_bf16_proj/scratch
L='#define WQ_LIST(X) X(128, 2, 2, 9, 5, 3, 1) X(128, 2, 2, 9, 5, 2, 1) X(256, 2, 2, 6, 2, 3, 1) X(32, 1, 2, 16, 8, 3, 4) X(32, 1, 2, 16, 8, 1, 4)\n#define WQ_ABL_LIST(X) X(128, 2, 2, 9, 5, 10, 3, 1) X(256, 2, 2, 6, 2, 10, 3, 1) X(32, 1, 2, 16, 8, 10, 3, 4) X(128, 2, 2, 9, 5, 446, 3, 1)\n'
WQLOCKALL=1 WQNAME=wqil0 WQFLAGS="-DWQ_ABL -DWQ_IL=0" WQPRE="$L" timeout 600 python3 wqtest.py \
 unpooler:128:128:2:2:9:5:0:3:1:1 unpooler:128:128:2:2:9:5:10:3:1:1 unpooler:128:128:2:2:9:5:446:3:1:1 unpooler:128:128:2:2:9:5:0:2:1:1 \
 unpooler:256:256:2:2:6:2:0:3:1:1 unpooler:256:256:2:2:6:2:10:3:1:1 \
 pooler:32:32:1:2:16:8:0:3:4:1 pooler:32:32:1:2:16:8:10:3:4:1 pooler:32:32:1:2:16:8:0:1:4:1
echo "=== WQ_IL=2 (no interleave) ==="
WQLOCKALL=1 WQNAME=wqil2 WQFLAGS="-DWQ_ABL -DWQ_IL=2" WQPRE="$L" timeout 600 python3 wqtest.py \
 unpooler:128:128:2:2:9:5:0:3:1:1 unpooler:128:128:2:2:9:5:10:3:1:1 unpooler:256:256:2:2:6:2:10:3:1:1 pooler:32:32:1:2:16:8:10:3:4:1
