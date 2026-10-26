#!/bin/bash
cd /work/muse_bf16_proj/scratch
L='#define WQ_LIST(X) X(128, 2, 2, 9, 5, 12, 1) X(128, 2, 2, 9, 5, 2, 1) X(128, 2, 2, 8, 4, 12, 1)\n#define WQ_ABL_LIST(X) X(128, 2, 2, 9, 5, 10, 12, 1) X(128, 2, 2, 9, 5, 10, 2, 1) X(128, 2, 2, 9, 5, 446, 12, 1)\n'
WQLOCKALL=1 WQNAME=wqub1 WQFLAGS="-DWQ_ABL" WQPRE="$L" timeout 600 python3 wqtest.py \
 unpooler:128:128:2:2:9:5:0:2:1:1 unpooler:128:128:2:2:9:5:0:12:1:1 unpooler:128:128:2:2:8:4:0:12:1:1 \
 unpooler:128:128:2:2:9:5:10:2:1:1 unpooler:128:128:2:2:9:5:10:12:1:1 unpooler:128:128:2:2:9:5:446:12:1:1 \
 pooler:128:128:2:2:9:5:0:12:1:1
