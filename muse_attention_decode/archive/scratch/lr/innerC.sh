#!/bin/bash
# local decode timelines (probe43 stamps) with the fair burst off / on (d16s, d32s, d1f)
cd /work/muse_attention_decode
W=/work/muse_attention_decode
for f in sub_probe43v556.py sub_probe43v556fb.py sub_probe43v556.py sub_probe43v556fb.py; do
  echo "== $f"
  timeout 600 python3 -c "import importlib.util; s = importlib.util.spec_from_file_location('pr', '$W/scratch/lr/$f'); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)" 2>&1 | grep -E "P43|Error|error"
done
