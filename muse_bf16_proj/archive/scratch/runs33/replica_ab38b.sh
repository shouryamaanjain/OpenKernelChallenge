#!/bin/bash
# Local judge replica (harness/run.py: tests + paired SGLang timing, takes the GPU lock itself for timing): tonight's
# scored build exp38s vs the deployed base sub_v146, alternating, 2 rounds each -> scratch/runs33/replica_ab38.log
cd /work/muse_bf16_proj
for r in 3 4 5; do
  for f in scratch/runs33/exp38s.py scratch/runs31/sub_v146.py; do
    echo "== $f round $r $(date -u +%T)"
    timeout 2400 python /work/harness/run.py /work/muse_bf16_proj $f 2>&1 | grep -E "^load|GEOMEAN|TESTS FAILED|FAIL" | tail -8
  done
done
echo "done $(date -u +%T)"
