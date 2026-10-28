#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 1200 python -c "import importlib.util,sys; s=importlib.util.spec_from_file_location('icp','scratch/icp2_v310.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)" 2>&1 | grep -E "^IC|^AB|ERR|fail"
echo DONE
