#!/bin/bash
# exp3d check build validation (container, under the GPU lock): tests 9/9 + prepare() with the [diag] esc lines
cd /work/muse_bf16_proj
F=${1:-scratch/runs31/exp3d.py}
echo "== $F $(wc -c < $F) B, first line: $(head -1 $F)"
echo "== tests $(date -u +%T)"; timeout 1200 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |FAIL|rror|\[diag\]" | tail -30
MOD=$(grep -o 'load_inline("muse_proj_[A-Za-z0-9_]*"' $F | head -1 | cut -d'"' -f2)
echo "== stack audit ($MOD)"; cuobjdump --dump-resource-usage /root/.cache/torch_extensions/py312_cu130/$MOD/$MOD.so 2>/dev/null | grep -o 'STACK:[0-9]*' | sort | uniq -c
echo "== done $(date -u +%T)"
