#!/bin/bash
flock /work/.gpu.lock bash /work/muse_attention_decode/scratch/lr/innerH.sh
echo DONEH
