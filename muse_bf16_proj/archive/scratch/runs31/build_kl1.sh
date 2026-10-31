#!/bin/bash
# build_kl1.sh: H200 probe = v111 + wqkl candidates (pooler / unpooler / o m=128), then local validation (H100)
cd /home/ubuntu/okc-work/muse_bf16_proj
SPEC=${SPEC:-"pooler:128:6:4:2:4096;unpooler:128:6:4:1:4096;o:128:6:4:1:4096;pooler:128:4:4:2:4096;unpooler:128:4:4:1:4096"}
python3 scratch/wqxp/add_wqkl.py sub_v111.py scratch/runs31/probe_kl1.py "$SPEC" || exit 1
grep -n 'load_inline("muse_proj' scratch/runs31/probe_kl1.py | head -2
cp scratch/runs31/probe_kl1.py probe_kl1.py
docker exec okc bash -lc "cd /work/muse_bf16_proj && flock /work/.gpu.lock scratch/mq/val_probe.sh probe_kl1.py" > scratch/runs31/val_kl1.log 2>&1
grep -E "test (PASS|FAIL)|prepare|bad|FAIL|rror|MISMATCH|wqkl" scratch/runs31/val_kl1.log | cut -c1-220 | tail -30
