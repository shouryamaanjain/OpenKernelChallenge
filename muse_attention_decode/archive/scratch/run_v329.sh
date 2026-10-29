#!/bin/bash
cd /work
timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v329.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror" | cut -c1-60 | sort | uniq -c | head -20
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python scratch/tl/tl_clk.py scratch/tl/sub_v329tl8g3l.py 6 scratch/tl/names_8g3loop.json 2>&1 | grep -v Warn
flock /work/.gpu.lock timeout 1500 python scratch/abtime.py 6,8,10,6,8,10,6,6 sub_v315.py sub_v329.py sub_v315.py 2>&1 | grep -v Warn | tail -8
echo DONE
