#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_v291.txt 2>/dev/null; do sleep 5; done
echo L2
flock /work/.gpu.lock timeout 900 python scratch/tl/tl_clk_l2.py scratch/tl/sub_v276tl8qp.py 9 scratch/tl/names_8q_phase.json 2>&1 | grep -v Warn | tail -30
echo DRAM
flock /work/.gpu.lock timeout 900 python scratch/tl/tl_clk.py scratch/tl/sub_v276tl8qp.py 9 scratch/tl/names_8q_phase.json 2>&1 | grep -v Warn | tail -30
echo DONE
