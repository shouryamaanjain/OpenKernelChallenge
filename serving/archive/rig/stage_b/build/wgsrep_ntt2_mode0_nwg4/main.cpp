#include <torch/extension.h>
void run(int nst, torch::Tensor out, torch::Tensor sink, int grid, torch::Tensor gw, torch::Tensor gx);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("run", torch::wrap_pybind_function(run), "run");
}