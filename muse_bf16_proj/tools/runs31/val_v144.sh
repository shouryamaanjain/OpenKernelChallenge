#!/bin/bash
# v144 quick validation (run in the container under the GPU lock): tests 9/9, candcheck of the layers given in $LAYERS
# (default all), nearcheck incl. o m=129/200/255 (og MW=2 guard), held-out seed 99 candcheck, stack audit of the module.
#   docker exec okc bash -lc "cd /work/muse_bf16_proj && flock /work/.gpu.lock scratch/runs31/val_v144.sh scratch/runs31/sub_v144.py"
cd /work/muse_bf16_proj
F=${1:-scratch/runs31/sub_v144.py}
L=${LAYERS:-o,pooler,qkv_gate,unpooler,router}
echo "== $F $(wc -c < $F) B, first line: $(head -1 $F)"
echo "== tests"; timeout 900 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |FAIL|rror" | tail -10
echo "== candcheck ($L)"; ONLY=$L timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -10
echo "== nearcheck"; timeout 900 python scratch/pp/nearcheck.py $F qkv_gate:2 qkv_gate:12 unpooler:3 unpooler:6 pooler:3 o:3 o:24 o:129 o:200 o:255 2>&1 | grep -E "FAIL|bad|rror" | tail -8
echo "== seed 99 candcheck"; WSEED=99 ONLY=$L timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror" | tail -6
MOD=$(grep -o 'load_inline("muse_proj_[A-Za-z0-9_]*"' $F | head -1 | cut -d'"' -f2)
echo "== stack audit ($MOD)"; cuobjdump --dump-resource-usage /root/.cache/torch_extensions/py312_cu130/$MOD/$MOD.so 2>/dev/null | grep -o 'STACK:[0-9]*' | sort | uniq -c
