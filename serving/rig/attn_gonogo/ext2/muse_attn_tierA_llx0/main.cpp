#include <torch/extension.h>

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
         torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor gpart, torch::Tensor counter, torch::Tensor out,
         int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window, int64_t rope,
         int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale);

void run_lean8s(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, double qk_scale, int64_t var);
void run_lean1s(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, int64_t B, double qk_scale, int64_t var);
std::vector<int64_t> cluster_caps();

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("run", torch::wrap_pybind_function(run), "run");
m.def("run_lean8s", torch::wrap_pybind_function(run_lean8s), "run_lean8s");
m.def("run_lean1s", torch::wrap_pybind_function(run_lean1s), "run_lean1s");
m.def("cluster_caps", torch::wrap_pybind_function(cluster_caps), "cluster_caps");
}