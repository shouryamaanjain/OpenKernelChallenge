// Extracted verbatim from final/submission_final_v341.py (variable TRACE_CU) by the export script.
// optional in-kernel trace buffer helper (compiled only with TRACE).
// It is compiled at run time with torch.utils.cpp_extension.load_inline; see kernels/README.md for the flags.


torch::Tensor get_trace() {
  auto t = torch::empty({132 * 128}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_trace, sizeof(unsigned long long) * 132 * 128, 0, cudaMemcpyDeviceToDevice);
  return t;
}
