#include <torch/extension.h>
void run(int nst, torch::Tensor out, torch::Tensor sink, int grid, torch::Tensor gw, torch::Tensor gx);
std::vector<int64_t> attrs();
int smem_bytes();
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("run", torch::wrap_pybind_function(run), "run");
m.def("attrs", torch::wrap_pybind_function(attrs), "attrs");
m.def("smem_bytes", torch::wrap_pybind_function(smem_bytes), "smem_bytes");
}