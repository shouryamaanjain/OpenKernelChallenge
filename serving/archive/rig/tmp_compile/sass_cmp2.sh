#!/bin/bash
# sass_cmp2.sh (Nov 17): sass_cmp.sh with the build flags of the PL9 trees (MAXM 20,480 for route rows,
# SCRATCH_PAIRS_N 20,480, activation flags as get_activation_cuda_cflags gives none on this model), stale objects
# removed first, and a failed compile reported as a failure.
# CPU-only: compile the four expert-kernel builds from two trees and compare their device code (SASS), with the
# translation unit's anonymous-namespace hash in kernel names normalized. Run inside okc-serve:
#   bash /work/serving/rig/tmp_compile/sass_cmp.sh TREE_A TOPFILE_A SLOTFLAG_A ENTRY_A  TREE_B TOPFILE_B SLOTFLAG_B ENTRY_B
cd /work/serving/rig/tmp_compile
build() {  # dir tree topfile slotflag routes_entry
  local d=$1 tree=$2 top=$3 slot=$4 entry=$5
  mkdir -p $d
  local FL="-Xcompiler -fPIC -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I$tree/python/sglang/kernels/jit/include"
  rm -f $d/*.o $d/*.sass
  declare -A EXTRA=([routes]="-DMAXM_N=20480 -DSCRATCH_PAIRS_N=20480 $slot" [full]="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480" [rows8]="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480 -DA_PATH_ONLY -DEARLYARR" [rows32]="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480 -DA_PATH_ONLY -DMPASS -DEARLYARR")
  for b in rows8 rows32 full routes; do
    local fn=muse_spark_nvfp4_experts_forward; [[ $b == routes ]] && fn=$entry
    printf '#include <tvm/ffi/container/tensor.h>\n#include <tvm/ffi/dtype.h>\n#include <tvm/ffi/error.h>\n#include <tvm/ffi/extra/c_env_api.h>\n#include <tvm/ffi/function.h>\n#include "%s"\nnamespace sglang {\nTVM_FFI_DLL_EXPORT_TYPED_FUNC(forward, (%s));\n}\n' "$tree/python/sglang/kernels/jit/csrc/muse_spark/$top" "$fn" > $d/cuda_$b.cu
    ( CUDA_VISIBLE_DEVICES= /usr/local/cuda/bin/nvcc $FL ${EXTRA[$b]} -c $d/cuda_$b.cu -o $d/$b.o > $d/$b.log 2>&1; echo "$d $b rc=$? log $(wc -c < $d/$b.log) B" ) &
  done
}
build A "$1" "$2" "$3" "$4"
build B "$5" "$6" "$7" "$8"
wait
for b in rows8 rows32 full routes; do
  for d in A B; do
    CUDA_VISIBLE_DEVICES= /usr/local/cuda/bin/cuobjdump -sass $d/$b.o 2>/dev/null | sed -E 's/_GLOBAL__N__[0-9a-f]+_[0-9]+_[A-Za-z0-9_]+_cu_[0-9a-f]+/_ANON_/g; s/N[0-9]+_GLOBAL__N__[A-Za-z0-9_]+E?/_ANON_/g' > $d/$b.sass
  done
  if [[ ! -s A/$b.o || ! -s B/$b.o ]]; then echo "$b: COMPILE FAILED ($(head -c 300 A/$b.log | tr '\n' ' '))"; elif cmp -s A/$b.sass B/$b.sass; then echo "$b: SASS identical ($(wc -l < A/$b.sass) lines)"; else echo "$b: SASS DIFFERS ($(diff A/$b.sass B/$b.sass | grep -c '^[<>]') lines)"; fi
done
