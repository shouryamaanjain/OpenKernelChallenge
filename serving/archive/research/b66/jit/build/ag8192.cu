#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include "/work/serving/wt-j/python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh"
namespace sglang {
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, (MuseSparkAllGather<8192, 8, true>::run));
}  // namespace sglang
