#!/bin/bash
# compute-sanitizer pass over the layer's own kernels on sub_final48x.py, one shape per process (the GPU lock is released
# between shapes). usage: bash scratch/layer/san48.sh "racecheck synccheck" "bench0 bench6 bench2 bench4 test7 test9"
cd /home/ubuntu/okc-work/muse_moe_w4a16
RX='wgemm|bnd[0-9]|boundary|moeprep|2dg4kern|2og4kern|attn|lean8|moe_kernel|moe8|2rd4kern|2wq4kern|3wqx4kern|moe_fused|lfin'
for tool in $1; do for key in $2; do
  t0=$(date -u +%s)
  docker exec okc bash -c "cd /work/muse_moe_w4a16 && ONLY=$key flock /work/.gpu.lock timeout ${TMO:-600} /usr/local/cuda/bin/compute-sanitizer --tool $tool --print-limit 20 --kernel-name regex='$RX' python3 -u scratch/layer/sancheck48.py" > scratch/layer/san48_${tool}_${key}.log 2>&1
  rc=$?
  echo "$tool $key rc=$rc $(( $(date -u +%s) - t0 ))s | $(grep -E 'ERROR SUMMARY|RACECHECK SUMMARY|SYNCCHECK|: ran|EXCEPTION|dumped|Timeout|timed out' scratch/layer/san48_${tool}_${key}.log | tr '\n' ' ' | cut -c1-300)"
done; done
echo SAN48 DONE
