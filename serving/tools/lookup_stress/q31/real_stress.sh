#!/usr/bin/env bash
# b125/q31: real-text determinism stress on the two candidates and the two unfixed controls, one after the other.
S=/work/serving
for t in cand31:$S/research/b125/q31/tree-cand31 cand30:$S/research/b125/q30/tree-cand30 ctl27:$S/research/b127/assembler/tree-cand27 ctl26:$S/research/b119/tree-cand26; do
  n=${t%%:*}; tree=${t#*:}
  echo "=== $n ($tree) $(date -u +%T)"
  docker exec -e PYTHONDONTWRITEBYTECODE=1 okc-serve bash -c "cd /tmp && PYTHONPATH=$tree/python python3 $S/research/b125/q31/real_stress.py ${1:-20000} ${2:-32,16}" 2>&1 | grep -v Warning
done
echo "=== end $(date -u +%T)"
