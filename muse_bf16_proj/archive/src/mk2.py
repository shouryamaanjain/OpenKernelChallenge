# mk.py with lighter headers: the kernel sources go into CUDA_SRC without torch/extension.h and ATen/cuda/CUDAContext.h
# (load_inline already prepends torch/types.h to the .cu, which provides torch::Tensor, the factories and TORCH_CHECK;
# torch/extension.h adds pybind11 + torch/all.h, ~18 s more); the prelude only brings in the current stream.
import re, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
tmpl, outp = sys.argv[1], sys.argv[2]
s = open(root + tmpl).read()
PRELUDE = r'''#include <c10/cuda/CUDAStream.h>
namespace at { namespace cuda { using c10::cuda::getCurrentCUDAStream; } }'''
for name in re.findall(r'@@([A-Z0-9_]+)_CU@@', s):
    src = open(root + f'src/{name.lower()}.cu').read()
    src = src.replace('#include <torch/extension.h>\n', '').replace('#include <ATen/cuda/CUDAContext.h>\n', '')
    s = s.replace(f'@@{name}_CU@@', src)
s = s.replace('@@LIGHT_PRELUDE@@', PRELUDE)
open(root + outp, 'w').write(s)
print('wrote', outp, len(s))
