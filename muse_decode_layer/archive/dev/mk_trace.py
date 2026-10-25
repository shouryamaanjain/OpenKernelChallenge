"""Make a MOE_TRACE build of a submission (adds -DMOE_TRACE + get_trace, renames the moe module)."""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
import re
m = re.search(r'load_inline\("(muse_layer_[a-z0-9]+)_moe"', s)
s = s.replace(f'"{m.group(1)}_moe"', f'"{m.group(1)}_moetr"')
old2 = 'extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"], verbose=False)\n    return _moe'
assert s.count(old2) == 1
s = s.replace(old2, 'extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-DMOE_TRACE"], verbose=False)\n    return _moe')
s = s.replace('functions=["moe_forward"],', 'functions=["moe_forward", "get_trace"],')
i = s.index('MOE_CPP = """')
j = s.rindex('"""', 0, i)
s = s[:j] + '''
torch::Tensor get_trace() {
  auto t = torch::empty({132 * 128}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_trace, sizeof(unsigned long long) * 132 * 128, 0, cudaMemcpyDeviceToDevice);
  return t;
}
''' + s[j:]
s = s.replace('MOE_CPP = """', 'MOE_CPP = """\ntorch::Tensor get_trace();', 1)
open(dst, "w").write(s)
print("wrote", dst)
