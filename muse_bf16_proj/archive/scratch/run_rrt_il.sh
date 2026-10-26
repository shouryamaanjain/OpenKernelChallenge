#!/bin/bash
cd /work/muse_bf16_proj/scratch
timeout 600 python3 rrtest.py 8,16 b8,8 b16,8 t16,8,4 t16,8,1 t16,8,8 t8,8,4 t16,4,4
L='#define WQ_LIST(X) X(128, 2, 2, 9, 5, 3, 1) X(128, 2, 2, 9, 5, 2, 1) X(32, 1, 2, 16, 8, 3, 4) X(32, 1, 2, 16, 8, 1, 4)\n#define WQ_ABL_LIST(X) X(128, 2, 2, 9, 5, 10, 3, 1) X(128, 2, 2, 9, 5, 10, 2, 1) X(32, 1, 2, 16, 8, 10, 3, 4) X(32, 1, 2, 16, 8, 10, 1, 4)\n'
S="unpooler:128:128:2:2:9:5:0:2:1:1 unpooler:128:128:2:2:9:5:0:3:1:1 unpooler:128:128:2:2:9:5:10:2:1:1 unpooler:128:128:2:2:9:5:10:3:1:1 pooler:32:32:1:2:16:8:0:1:4:1 pooler:32:32:1:2:16:8:0:3:4:1 pooler:32:32:1:2:16:8:10:1:4:1 pooler:32:32:1:2:16:8:10:3:4:1"
echo "=== IL=0 ==="
WQLOCKALL=1 WQNAME=wqil0b WQFLAGS="-DWQ_ABL -DWQ_IL=0" WQPRE="$L" timeout 600 python3 wqtest.py $S
echo "=== IL=2 ==="
WQLOCKALL=1 WQNAME=wqil2b WQFLAGS="-DWQ_ABL -DWQ_IL=2" WQPRE="$L" timeout 600 python3 wqtest.py unpooler:128:128:2:2:9:5:0:3:1:1 unpooler:128:128:2:2:9:5:10:3:1:1 pooler:32:32:1:2:16:8:10:3:4:1
