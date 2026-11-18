#!/usr/bin/env bash
# b105: compute-sanitizer memcheck of the JIT RMSNorm kernel in the final tree (builder 2's report: not run).
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
T=/work/serving/snap-PL9q12
docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=$T/python timeout 1500 compute-sanitizer --tool memcheck python /work/serving/research/b105/f1_sanitize.py" > logs/memcheck-f1-q12.out 2>&1
st "b105-f1-memcheck snap-PL9q12 JIT RMSNorm under compute-sanitizer memcheck: exit $?; $(grep -E 'cases [0-9]+, mismatches' logs/memcheck-f1-q12.out | tail -1); $(grep -E 'predicate past' logs/memcheck-f1-q12.out | tail -1); sanitizer: $(grep -E 'ERROR SUMMARY|Invalid __global__|Program hit' logs/memcheck-f1-q12.out | sort | uniq -c | tr '\n' ';' | cut -c1-300)"
