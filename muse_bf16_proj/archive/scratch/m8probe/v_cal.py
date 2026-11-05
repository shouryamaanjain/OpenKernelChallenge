exec(open('/work/muse_bf16_proj/scratch/m8probe/v_pw.py').read())
_base_patch = patch
def patch(src):
    src = _base_patch(src)
    o = "if (lane == 0 && k == 0 && i == 3 && _tfs) _tfw[warp * 3] = clock64();"
    assert src.count(o) == 1
    return src.replace(o, o + "\nif (lane == 0 && k == 0 && i == 3 && _tfs && warp == 0) { _tfw[50] = clock64(); _tfw[51] = clock64(); }")
