#!/bin/bash
# exp7 local: tests, candcheck (o, pooler, qkv, unpooler), stack audit, cold A/B of the TPF twins vs their bases
cd /work/muse_bf16_proj
F=scratch/runs31/exp7.py
echo "== tests $(date -u +%T)"; timeout 1200 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |FAIL|rror" | tail -12
echo "== candcheck $(date -u +%T)"; ONLY=o,pooler,qkv_gate,unpooler timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -8
MOD=muse_proj_exp7
echo "== stack audit"; cuobjdump --dump-resource-usage /root/.cache/torch_extensions/py312_cu130/$MOD/$MOD.so 2>/dev/null | grep -o 'STACK:[0-9]*' | sort | uniq -c
echo "== bucket_ab $(date -u +%T)"; REPS=151 timeout 1800 python scratch/runs31/bucket_ab.py $F pooler:1 pooler:8 unpooler:16 qkv_gate:16 2>&1 | grep -v -E "^\[(tune|occ)\]" | grep -E "4503874513666789|1157425379120513765|2310346883727360741|4503874513668325|1157425379120515301|2310346883727362277|4503874513668145|1157425379120515121|2310346883727362097|13511073768457315|1166432578375304291|2319354082982151267"
echo "== done $(date -u +%T)"
