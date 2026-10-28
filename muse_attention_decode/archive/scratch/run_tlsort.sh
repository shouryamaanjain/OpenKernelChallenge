#!/bin/bash
cd /work/muse_attention_decode
for f in sub_v238tl1s sub_v242tl1s; do
  echo "== $f"
  python scratch/tl/tl_run.py scratch/tl/$f.py 3,5 scratch/tl/names_l1sort.json 2>&1 | grep -E "case|landed|hist|issued|loop end|final"
done
