#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include "/work/serving/wt-j/python/sglang/kernels/jit/csrc/muse_spark/row_sum.cuh"
namespace sglang {
TVM_FFI_DLL_EXPORT_TYPED_FUNC(muse_spark_row_sum, (muse_spark_row_sum<8, 128, true>));
}  // namespace sglang
