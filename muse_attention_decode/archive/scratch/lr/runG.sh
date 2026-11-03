#!/bin/bash
flock /work/.gpu.lock bash /work/muse_attention_decode/scratch/lr/innerG.sh
echo DONEG
