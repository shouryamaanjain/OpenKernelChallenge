# Trimmed builds of our current non-rd routes for the probe anchors: sk15 (o m=1, unpooler m<=8) and mke (qkv m=16).
# Prefixed p40a_. The instantiation lists of src/sk15.cu and src/mk.cu are cut down to the configs used.
import re, hashlib
from torch.utils.cpp_extension import load_inline


def p40a_trim(src, macro_names, keep):
    """Remove every invocation line of the given instantiation macros except the calls listed in keep."""
    out = []
    for line in src.split('\n'):
        s = line.strip()
        calls = re.findall(r'\b(?:' + '|'.join(macro_names) + r')\([^()]*\)', s)
        if calls and not s.startswith('#define') and re.sub(r'\b(?:' + '|'.join(macro_names) + r')\([^()]*\)', '', s).strip() == '':
            kept = [c for c in calls if c.replace(' ', '') in keep]
            out.append('  ' + ' '.join(kept))
        else:
            out.append(line)
    return '\n'.join(out)


def p40a_build(sk15_src, mk_src, name, with_mk=True):
    sk = p40a_trim(sk15_src, ['SK15', 'SK15A'], {'SK15(3,1,false)', 'SK15(4,1,false)', 'SK15(3,4,false)', 'SK15(4,4,false)'})
    mk = p40a_trim(mk_src, ['MKL', 'MKW', 'MKA', 'MKE', 'MKR'], {'MKE(16,4,3,4)', 'MKL(16,4,3,4)'})
    src = sk + ('\n' + mk if with_mk else '')
    cpp = ('void sk15_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc, '
           'int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router, int64_t abl);\n')
    if with_mk:
        cpp += ('void mk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base, '
           'int64_t MT, int64_t SPC, int64_t CL, int64_t R, int64_t baseb, int64_t router, int64_t abl, torch::Tensor dbg);\n')
    nm = name + '_' + hashlib.sha256(src.encode()).hexdigest()[:10]
    return load_inline(nm, cpp_sources=cpp, cuda_sources=src, functions=['sk15_run', 'mk_run'] if with_mk else ['sk15_run'],
                       extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-DD9_LAYOUT', '-DRD_ER4'],
                       extra_ldflags=['-lcuda'], verbose=False)
