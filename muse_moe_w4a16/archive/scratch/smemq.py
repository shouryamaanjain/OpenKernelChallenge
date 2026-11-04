import os, sys, importlib.util
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
spec = importlib.util.spec_from_file_location('m', 'sub_v338.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
from torch.utils.cpp_extension import load_inline
src = m._X_CUDA_SRC + '\nint64_t okc_smem_query() { return (int64_t)okc_smem_bytes(); }\nint64_t okc_smem_struct() { return (int64_t)sizeof(okc::Smem); }\n'
defs = list(m._X_MAIN_DEFINES) + ["-DOKC_PRMTSC=1", f"-DOKC_NS={m._X_MAIN_NS}", "-DOKC_NSF=3"]
mod = load_inline(name='smemq_v338b', cpp_sources=m._X_CPP_SRC + '\nint64_t okc_smem_query();\nint64_t okc_smem_struct();\n', cuda_sources=src,
                  functions=['okc_smem_query', 'okc_smem_struct'], extra_cuda_cflags=['-O1', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20'] + defs, verbose=False)
print('smem total', mod.okc_smem_query(), 'Smem struct', mod.okc_smem_struct(), 'max 232448')
