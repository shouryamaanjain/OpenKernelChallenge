#!/usr/bin/env bash
# Unit tests in the judge's image (okc-serve), small CUDA, no GPU slot (task: < 2 GB beside the ladder).
#   run_tests.sh TAG TREE      e.g. run_tests.sh q27 /work/serving/research/b127/assembler/tree-cand27
# PYTHONDONTWRITEBYTECODE keeps root-owned __pycache__ out of wt-astra-dp (read only for us) and out of the tree.
set -uo pipefail
TAG=$1; TREE=$2; OUT=/home/ubuntu/okc-work/serving/research/b127/assembler/pytest-$TAG.out
{
  echo "=== $(date -u +%T) tests from wt-astra-dp/ASTRA_NOTES on PYTHONPATH=$TREE/python"
  docker exec -e PYTHONDONTWRITEBYTECODE=1 okc-serve bash -c "cd /work/serving/wt-astra-dp && PYTHONPATH=$TREE/python python3 -c 'import sglang.kernels.ops.speculative.dflash as d, sglang.srt.speculative.dflash_worker_v2 as w; print(\"imports:\", d.__file__, w.__file__)'"
  docker exec -e PYTHONDONTWRITEBYTECODE=1 okc-serve bash -c "cd /work/serving/wt-astra-dp && PYTHONPATH=$TREE/python python3 -m pytest -q -p no:cacheprovider ASTRA_NOTES/test_lookup.py ASTRA_NOTES/test_lookup_guard.py"
  echo "=== exit $? at $(date -u +%T)"
} > $OUT 2>&1
tail -40 $OUT
