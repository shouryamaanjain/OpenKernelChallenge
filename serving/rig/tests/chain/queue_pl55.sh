#!/usr/bin/env bash
# Queue 55 (after pl53, before pl54): bench of "lean4" (GPU alone): lean3's GEMM blocks with the finalize's dense
# input gathered per slice of rows instead of scattered with a dump row. pl53-0: lean3 is bit-equal to the fused
# kernel but x1.12-1.22 of lean2's time; the extra is ~2.5 us per MiB of routes scanned per slice (every slice's
# index_copy_ read all routes and wrote most to the spare row).
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl53 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
B="docker exec okc-serve python3 /work/serving/rig/bench/bf16_loop_bench.py"
$B --rows 16384,10928,8192 > logs/bf16-lean4-uniform.out 2>&1
for L in 0 61; do $B --rows 16384,10928 --routes /work/serving/rig/real/analysis/routes_prompt_night1.npy --layer $L --rank -1 > logs/bf16-lean4-L$L.out 2>&1; done
st "pl55 bench of lean4 (gathered finalize) | uniform: $(grep 'lean4 block 8192 step 4096\|lean2 with' logs/bf16-lean4-uniform.out | sed 's/ (fp32 reductions)//; s/(default flag was True)//' | cut -c1-150 | tr '\n' ';') | layer 0 recorded: $(grep 'lean4 block 8192 step 4096' logs/bf16-lean4-L0.out | sed 's/ (fp32 reductions)//' | cut -c1-200 | tr '\n' ';') | layer 61 recorded: $(grep 'lean4 block 8192 step 4096' logs/bf16-lean4-L61.out | sed 's/ (fp32 reductions)//' | cut -c1-200 | tr '\n' ';')"
st "queue pl55 done"
