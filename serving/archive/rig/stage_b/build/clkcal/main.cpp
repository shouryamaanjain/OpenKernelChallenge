#include <torch/extension.h>
void run(torch::Tensor out, int64_t iters);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("run", torch::wrap_pybind_function(run), "run");
}