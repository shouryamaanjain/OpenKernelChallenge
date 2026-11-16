#!/bin/bash
# Apply every spec to the originals, check code equality and lint, stage, and print the diff size.
set -u
B=/home/ubuntu/okc-work/serving/research/b84
WT=/home/ubuntu/okc-work/serving/wt-diet
CU=$WT/python/sglang/kernels/jit/csrc/muse_spark
mkdir -p $B/reports
rc=0
for f in nvfp4_experts.cuh verify_attention.cuh nvfp4_experts_ptx.cuh expert_lending.cuh nvfp4_experts_launch.cuh nvfp4_experts_routes.cuh; do
  if [ -f $B/spec/$f.spec ]; then
    python3 $B/tools/apply_spec.py $B/spec/$f.spec $B/orig/muse_spark/$f $CU/$f --report $B/reports/$f.tsv || rc=1
  else
    cp $B/orig/muse_spark/$f $CU/$f
  fi
  python3 /home/ubuntu/okc-work/serving/rig/tools/code_equal.py $B/orig/muse_spark/$f $CU/$f || rc=1
done
declare -A PY=(
  [muse_spark_nvfp4_experts.py]=$WT/python/sglang/kernels/ops/moe/muse_spark_nvfp4_experts.py
  [muse_spark_expert_lending.py]=$WT/python/sglang/kernels/ops/moe/muse_spark_expert_lending.py
  [muse_spark_verify_attention.py]=$WT/python/sglang/kernels/ops/attention/muse_spark_verify_attention.py
  [layers_muse_spark_expert_lending.py]=$WT/python/sglang/srt/layers/muse_spark/muse_spark_expert_lending.py
)
for k in "${!PY[@]}"; do
  if [ -f $B/spec/$k.spec ]; then
    python3 $B/tools/apply_spec.py $B/spec/$k.spec $B/orig/py/$k ${PY[$k]} --report $B/reports/$k.tsv || rc=1
  else
    cp $B/orig/py/$k ${PY[$k]}
  fi
  python3 $B/tools/py_equal.py $B/orig/py/$k ${PY[$k]} || rc=1
  python3 -m py_compile ${PY[$k]} || rc=1
done
python3 $B/tools/lint.py $CU/{nvfp4_experts,verify_attention,nvfp4_experts_ptx,expert_lending,nvfp4_experts_launch,nvfp4_experts_routes}.cuh "${PY[@]}" | grep -v '^note: .*\.py:' || true
cd $WT && git add -A python/sglang && echo "DIFF BYTES: $(git diff --cached 297e54fd -- python/sglang | wc -c)  (start 402043, saved $((402043 - $(git diff --cached 297e54fd -- python/sglang | wc -c))))"
echo "rc=$rc"
