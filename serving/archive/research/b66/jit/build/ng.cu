#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include "/work/serving/wt-j/python/sglang/kernels/jit/csrc/muse_spark/norm_gate.cuh"
namespace sglang {
TVM_FFI_DLL_EXPORT_TYPED_FUNC(rms_norm_gate, (NormGateKernel<bf16_t, 64, true>::run));
}  // namespace sglang
