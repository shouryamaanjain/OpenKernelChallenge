#!/bin/bash
cd /work/muse_attention_decode
echo "== attn_kernel sliding batch (d16, d32 sliding)"
python scratch/tl/tl_run.py scratch/tl/sub_v238tl1.py 2,4 scratch/tl/names_l1m4.json 2>&1 | grep -vE "^\s*$"
echo "== attn8g3 (verify16 sliding)"
python scratch/tl/tl_run.py scratch/tl/sub_v238tl8g3.py 8 scratch/tl/names_8g3b.json 2>&1 | grep -vE "^\s*$"
echo "== attn8g (verify32 sliding)"
python scratch/tl/tl_run.py scratch/tl/sub_v238tl8g.py 10 scratch/tl/names_8g_v175.json 2>&1 | grep -vE "^\s*$"
echo "== attn8q (verify16/32 full)"
python scratch/tl/tl_run.py scratch/tl/sub_v238tl8q.py 9,11 scratch/tl/names_8q4.json 2>&1 | grep -vE "^\s*$"
