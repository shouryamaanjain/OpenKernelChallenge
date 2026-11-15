#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include "/work/serving/wt-j/python/sglang/kernels/jit/csrc/muse_spark/routing.cuh"
namespace sglang {
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fused_muse_spark_routing, (fused_muse_spark_routing<8, 8, 0, 4, true>));
}  // namespace sglang
