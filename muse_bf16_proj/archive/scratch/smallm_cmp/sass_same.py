# Existing rd codes must compile to the same SASS after the smallm changes: explicitly instantiate a set of existing
# configurations from src/rd_pre_smallm.cu and src/rd.cu (torch-free copies) and diff the SASS bodies.
import re, subprocess, sys
root = '/work/muse_bf16_proj/'
out = root + 'scratch/smallm_cmp/sass_same/'
# (MT, ST, WK, S, RT, D9, XJ, OB, CP, KUC): template parameters of existing rd_run instantiations
CFGS = [(1, 1, 4, 1, 1, 1, 0, 8, 0, 4), (1, 2, 8, 1, 1, 1, 0, 1, 0, 2), (2, 2, 4, 1, 1, 1, 0, 1, 2, 4),
        (2, 2, 8, 1, 1, 1, 0, 1, 2, 16), (1, 1, 4, 4, 1, 1, 0, 8, 0, 8), (2, 2, 4, 4, 1, 1, 0, 1, 0, 8),
        (1, 1, 16, 1, 1, 1, 0, 2, 0, 1), (4, 2, 8, 1, 1, 1, 0, 1, 0, 2), (2, 2, 8, 1, 1, 0, 0, 1, 0, 0),
        (4, 3, 4, 2, 1, 1, 1, 1, 0, 0), (2, 1, 8, 2, 2, 0, 0, 1, 0, 0), (1, 2, 4, 4, 1, 1, 0, 1, 0, 0)]
RCFGS = [(1, 16, 8, 4), (2, 16, 8, 1), (4, 16, 4, 4), (1, 16, 8, 8), (2, 16, 8, 4)]
def src(path):
    t = open(path).read()
    t = t[:t.index('}  // namespace rd')] + '}  // namespace rd\n'
    t = t.replace('#include <torch/extension.h>', '#include <cuda_runtime.h>').replace('#include <ATen/cuda/CUDAContext.h>', '')
    inst = '\n'.join(f'template __global__ void rd::kern<{", ".join(map(str, c))}>(const uint8_t* __restrict__, const __nv_bfloat16* __restrict__, '
                     f'__nv_bfloat16* __restrict__, const uint32_t* __restrict__, int, int, int, int, uint32_t);' for c in CFGS)
    inst += '\n' + '\n'.join(f'template __global__ void rd::rrt<{", ".join(map(str, c))}>(const uint8_t* __restrict__, const __nv_bfloat16* __restrict__, '
                     f'float* __restrict__, int, int, int);' for c in RCFGS)
    return '#define RD_ER4\n#define D9_LAYOUT\n' + t + inst + '\n'
res = {}
for tag, path in (('old', root + 'src/rd_pre_smallm.cu'), ('new', root + 'src/rd.cu')):
    open(out + tag + '.cu', 'w').write(src(path))
    subprocess.run(['nvcc', '-O3', '-gencode=arch=compute_90a,code=sm_90a', '-cubin', '-o', out + tag + '.cubin', out + tag + '.cu'], check=True)
    sass = subprocess.run(['cuobjdump', '-sass', out + tag + '.cubin'], capture_output=True, text=True, check=True).stdout
    funcs = {}
    for blk in sass.split('Function : ')[1:]:
        name = blk.split('\n', 1)[0].strip()
        body = [re.sub(r'/\*[0-9a-f]{4}\*/', '', l).split(';')[0].strip() for l in blk.split('\n')[1:] if re.search(r'/\*[0-9a-f]{4}\*/', l)]
        m_ = re.match(r'_ZN2rd(4kern|3rrt)ILi(.*?)EEEv', name)
        vals = tuple(int(v) for v in re.findall(r'Li(-?\d+)E', 'Li' + m_.group(2) + 'E'))
        key = (m_.group(1),) + (vals[:10] if m_.group(1) == '4kern' else vals[:4])
        funcs[key] = body
    res[tag] = funcs
same = 0
for c in [('4kern',) + c for c in CFGS] + [('3rrt',) + c for c in RCFGS]:
    a, b = res['old'].get(c), res['new'].get(c)
    ok = a is not None and a == b
    same += ok
    print(c, 'IDENTICAL' if ok else f'DIFFER (old {len(a) if a else None} new {len(b) if b else None} instrs)')
print(f'{same}/{len(CFGS) + len(RCFGS)} identical')
