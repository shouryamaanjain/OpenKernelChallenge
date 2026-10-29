#!/bin/bash
# usage: run_tl.sh impl.py cases names.json outfile
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python scratch/tl/tl_clk.py "$1" "$2" "$3" > "$4" 2>&1
echo DONE >> "$4"
