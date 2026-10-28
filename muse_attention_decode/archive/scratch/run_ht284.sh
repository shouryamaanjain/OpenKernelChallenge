#!/bin/bash
cd /work
for v in v284 v285; do
  echo "== $v"
  timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_$v.py --no-bench 2>&1 | grep -E "test|PASS|FAIL|passed|Error|error" | tail -20
done
echo DONE
