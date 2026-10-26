#!/bin/bash
cd /work/muse_bf16_proj/scratch
timeout 600 python3 rrtest.py 8,16,32 b8,8 t16,8,4 t16,8,1 t16,4,4 t16,8,8 t16,4,1
L='#define WQ_LIST(X) X(128, 2, 2, 4, 5, 22, 1) X(128, 2, 2, 6, 5, 22, 1) X(128, 2, 2, 8, 5, 22, 1) X(128, 2, 2, 6, 6, 22, 1) X(128, 1, 2, 6, 6, 22, 2) X(128, 1, 2, 8, 6, 22, 2) X(128, 1, 2, 4, 6, 21, 4)\n#define WQ_ABL_LIST(X) X(128, 2, 2, 6, 5, 10, 22, 1) X(128, 2, 2, 6, 5, 5, 22, 1)\n'
WQLOCKALL=1 WQNAME=wqwc3 WQFLAGS="-DWQ_ABL" WQPRE="$L" timeout 600 python3 wqtest.py \
 unpooler:128:128:2:2:4:5:0:22:1:1 unpooler:128:128:2:2:6:5:0:22:1:1 unpooler:128:128:2:2:8:5:0:22:1:1 unpooler:128:128:2:2:6:6:0:22:1:1 \
 unpooler:128:128:2:2:6:5:10:22:1:1 unpooler:128:128:2:2:6:5:5:22:1:1 \
 pooler:128:128:1:2:6:6:0:22:2:1 pooler:128:128:1:2:8:6:0:22:2:1 pooler:128:128:1:2:4:6:0:21:4:1
