#!/usr/bin/env bash
# b105: decode kernel census of the final tree (snap-PL9q12) at TP1 with one judge rank's shapes, to compare with
# research/b99/tp1-c1 (snap-PL9q9): is the JIT RMSNorm in the verify graph, and does the experts kernel start
# earlier after the attention boundary (branch_crit.py)? Run inside rig/gpu_slot.sh.
cd /home/ubuntu/okc-work/serving
st() { echo "$1 $(date -u +%T)" >> rig/logs/chain-pl.status; }
bash research/b99/run_census.sh 1 tp1q12 /work/serving/snap-PL9q12 -rank32 > research/b105/census_q12.out 2>&1
python3 research/b99/census.py decode research/b99/tp1q12-c1.sqlite --json research/b99/tp1q12-c1.json > research/b99/tp1q12-c1.decode.txt 2>&1
python3 research/b99/branch_crit.py research/b99/tp1q12-c1.sqlite > research/b105/branch_q12.txt 2>&1
python3 research/b99/branch_crit.py research/b99/tp1-c1.sqlite > research/b105/branch_q9.txt 2>&1
st "b105-census snap-PL9q12 at TP1 (-rank32): $(grep -m1 'steps found' research/b99/tp1q12-c1.decode.txt | cut -c1-120) | q9: $(grep -m1 'steps found' research/b99/tp1-c1.decode.txt | cut -c1-120) | branch q12: $(tr '\n' ';' < research/b105/branch_q12.txt | cut -c1-300) | branch q9: $(tr '\n' ';' < research/b105/branch_q9.txt | cut -c1-300)"
