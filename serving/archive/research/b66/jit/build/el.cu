#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include "/work/serving/wt-j/python/sglang/kernels/jit/csrc/muse_spark/expert_lending.cuh"
namespace sglang {
TVM_FFI_DLL_EXPORT_TYPED_FUNC(route_histogram, (muse_spark_route_histogram));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mask_lent_routes, (muse_spark_lent_routes_mask));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pack_borrowed_rows, (muse_spark_borrowed_rows_pack));
}  // namespace sglang
