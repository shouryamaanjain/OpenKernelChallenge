#!/usr/bin/env bash
# Queue 91 (PL9q11 step 2; one process, run inside rig/gpu_slot.sh): change 2 sends parts of 4,096-8,191 rows to the
# BF16 experts' by-expert path (MuseSpark1xMoE._sorted_bf16_experts; bench variant "lean4 block 8192 step 0" is the same
# arithmetic: GEMM blocks of 8,192 routes, fp32 reductions, finalize gathered in even slices of <= 4,096 rows) instead
# of stock's fused Triton experts. One rank's judge shapes (32 of 256 experts, 4096 wide, top-8, H200 Triton configs).
# Hypotheses: (a) equal share 1.0000 with max |diff| 0 at every size (the path is exact against the fused kernel);
# (b) time within x1.05 of the fused kernel at 4,096 rows (it was x0.74 at 8,200 and host-bound below ~8K rows).
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
B="docker exec okc-serve python3 /work/serving/rig/bench/bf16_loop_bench.py --reps 20"
R=/work/serving/rig/real/analysis/routes_prompt_night1.npy
$B --rows 4096,5120,6144,8192 > logs/bf16-q11-uniform.out 2>&1
for L in 0 61; do $B --rows 4096,5120,6144,8192 --routes $R --layer $L --rank -1 > logs/bf16-q11-L$L.out 2>&1; done
$B --rows 4096,5120,6144,8192 > logs/bf16-q11-uniform2.out 2>&1
S=$(python3 /home/ubuntu/okc-work/serving/research/b98/bench_summary.py uniform=logs/bf16-q11-uniform.out layer0=logs/bf16-q11-L0.out layer61=logs/bf16-q11-L61.out uniform2=logs/bf16-q11-uniform2.out | sed 's/ (local routes [0-9]*, busiest expert [0-9]*)//' | tr '\n' ';')
st "pl91 bench (H100, one process) of the BF16 by-expert path against the fused Triton path at 4,096-8,192 rows: ${S:-no lines parsed}"
st "queue pl91 done"
