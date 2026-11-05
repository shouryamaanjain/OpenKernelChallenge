#!/bin/bash
# Full local validation of one implementation: the 16 judge tests, the 12 scored shapes, and graph-replay stress
# (fresh inputs each replay) on decode1 full, verify16 full and decode1 sliding.
f=$1
cd /work
timeout 1800 python harness/run.py muse_attention_decode $f --reps 1 2>&1 | grep -E "test (PASS|FAIL)" | cut -c1-12 | sort | uniq -c
cd /work/muse_attention_decode/scratch
timeout 1800 python benchcheck.py /work/$f 0,1,2,3,4,5,6,7,8,9,10,11 2>&1 | awk '{print $1, $2}' | tr '\n' ' '; echo
for c in 1 9 0; do timeout 600 python stress.py /work/$f $c 300 2>&1 | tail -1; done
