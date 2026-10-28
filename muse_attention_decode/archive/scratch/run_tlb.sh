#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_v289.txt 2>/dev/null; do sleep 5; done
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_tlb1.py 0 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 0,0,0,0 sub_v276.py sub_tlb1.py 2>&1 | grep -v Warn | tail -4
flock /work/.gpu.lock timeout 900 python scratch/icache/ic.py 0 sub_tlb1.py 9 2>&1 | grep -v Warn | tail -1
flock /work/.gpu.lock timeout 900 python scratch/icache/ic.py 0 sub_v276.py 9 2>&1 | grep -v Warn | tail -1
echo DONE
