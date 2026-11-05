import sys, importlib.util
from torch.utils.cpp_extension import load_inline
path = sys.argv[1]; flags = sys.argv[2].split(',') if len(sys.argv) > 2 and sys.argv[2] else []
spec = importlib.util.spec_from_file_location("m", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
base = getattr(m, 'BASE_FLAGS', [])
cu = m.CUDA_SRC + "\nint64_t smem_size() { return SMEM_BYTES; }\nint64_t sched_size() { return sizeof(Sched); }\n"
mod = load_inline("smemsz_" + str(abs(hash(cu + ''.join(flags))) % 100000), cpp_sources=m.CPP_SRC + "\nint64_t smem_size();\nint64_t sched_size();\n",
                  cuda_sources=cu, functions=["smem_size", "sched_size"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + base + flags)
print(path, flags, 'SMEM_BYTES', mod.smem_size(), 'Sched', mod.sched_size(), 'KB', mod.smem_size() / 1024)
