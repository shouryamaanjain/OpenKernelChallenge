#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include "/work/serving/wt-j/python/sglang/kernels/jit/csrc/muse_spark/verify_attention.cuh"
namespace sglang {
TVM_FFI_DLL_EXPORT_TYPED_FUNC(forward, (muse_spark_verify_attention_forward));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(max_active_clusters, (muse_spark_verify_attention_max_active_clusters));
}  // namespace sglang
