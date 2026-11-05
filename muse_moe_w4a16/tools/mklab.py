"""Build an H200 lab submission: base source + compile-time variants (flags or alternative sources) timed graph-to-graph
with a cold L2 in prepare(), plus a trace build of the base summarized per shape.
usage: python tools/mklab.py base.py out.py 'tag=-DFLAG,-DFLAG2' 'tag=SRC:path.py,-DFLAG' ..."""
import sys, re
import difflib
base, out = sys.argv[1], sys.argv[2]
specs = sys.argv[3:]
s = open(base).read()
base_cuda = re.search(r'CUDA_SRC = r"""(.*?)"""', s, re.S).group(1)


def make_patches(a_txt, b_txt):
    # line-range replacements (start, end, new text) against the base, applied last to first by position
    a, b = a_txt.splitlines(keepends=True), b_txt.splitlines(keepends=True)
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != 'equal':
            out.append((i1, i2, ''.join(b[j1:j2])))
    assert apply_patches(a_txt, out) == b_txt, 'patch mismatch'
    return out


def apply_patches(txt, patches):
    lines = txt.splitlines(keepends=True)
    for i1, i2, new in sorted(patches, key=lambda x: -x[0]):
        lines[i1:i2] = [new]
    return ''.join(lines)
lab_name = re.sub(r'\W', '_', out.split('/')[-1].replace('.py', ''))
variants, alt = [], {}
for sp in specs:
    tag, fl = sp.split('=', 1)
    flags = []
    for f in fl.split(',') if fl else []:
        if f.startswith('SRC:'):
            src = open(f[4:]).read()
            m = re.search(r'CUDA_SRC = r"""(.*?)"""', src, re.S)
            key = tag.upper()
            alt[key] = make_patches(base_cuda, m.group(1))
            flags.append('SRC:' + key)
        else:
            flags.append(f)
    variants.append((tag, flags))
lab_code = open('/work/muse_moe_w4a16/tools/lab_template.py').read()
lab_code = lab_code.replace('@LAB_NAME@', lab_name).replace('@VARIANTS@', repr(variants))
alt_code = '_ALT_PATCH = ' + repr(alt) + '\n'
# insert the lab code before kernel_fn, and call it at the end of prepare
assert s.count('def kernel_fn(') == 1
s = s.replace('def kernel_fn(', lab_code + '\n' + alt_code + '\n\ndef kernel_fn(')
old = """    _module()
    torch.cuda.synchronize()
    return state"""
if s.count(old) == 1:
    s = s.replace(old, """    lab_th = _lab_start()
    _module()
    torch.cuda.synchronize()
    try:
        _lab(state, lab_th)
    except Exception as ex:  # diagnostics only
        print("lab failed:", repr(ex)[:400], flush=True)
    return state""")
else:  # per-batch-size builds (v134+): the base module is _module() (all variants); prepare ends with the build joins
    old2 = """        _module(m)  # raise here if a build failed
    torch.cuda.synchronize()
    return state"""
    assert s.count(old2) == 1
    s = s.replace(old2, """        _module(m)  # raise here if a build failed
    torch.cuda.synchronize()
    try:
        _lab(state, _lab_start())
    except Exception as ex:  # diagnostics only
        print("lab failed:", repr(ex)[:400], flush=True)
    return state""")
open(out, 'w').write(s)
print('wrote', out, len(s), 'bytes; variants', [v[0] for v in variants])
