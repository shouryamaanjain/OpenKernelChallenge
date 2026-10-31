# add_occ.py <in_sub.py> <out_sub.py> <module_name>: add the [occ] cluster co-residency log line (end of prepare) and set
# the load_inline module name
import re, sys
inp, outp, modname = sys.argv[1:4]
s = open(inp).read()
occ = open('/home/ubuntu/okc-work/muse_bf16_proj/scratch/occ/occ.cu').read()
if 'occ_info' not in s:
    i = s.index('CUDA_SRC = r"""'); j = s.index('"""', i + 15)
    s = s[:j] + "\n#include <vector>\n" + occ + "\n" + s[j:]
    i = s.index('CPP_SRC = """'); j = s.index('"""', i + 13)
    s = s[:j] + "std::vector<int64_t> occ_info(int64_t threads, int64_t smem);\n" + s[j:]
    fl = re.search(r'functions=\[([^\]]*)\]', s)
    s = s[:fl.end() - 1] + ', "occ_info"' + s[fl.end() - 1:]
    pk = s.index("\ndef prepare(")
    nk = s.index("\ndef kernel_fn(", pk)
    rk = s.rindex("\n    return st\n", pk, nk)
    hook = '''
    try:   # H200 cluster co-residency of a 1-CTA/SM footprint (diagnostic log line only)
        _oc = _get_ext().occ_info(384, 200 << 10)
        print("[occ] " + torch.cuda.get_device_name() + " clusters (384 thr, 200 KB): " + " ".join(f"{i + 1}:{n}" for i, n in enumerate(_oc)), flush=True)
    except Exception as _e:
        print(f"[occ] failed: {str(_e)[:80]}", flush=True)'''
    s = s[:rk] + hook + s[rk:]
s = re.sub(r'load_inline\("muse_proj_\w+"', f'load_inline("{modname}"', s, count=1)
open(outp, 'w').write(s)
print("wrote", outp)
