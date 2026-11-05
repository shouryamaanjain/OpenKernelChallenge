import sys, importlib.util
sys.path.insert(0, '/work/muse_moe_w4a16')
spec = importlib.util.spec_from_file_location('lab', '/work/muse_moe_w4a16/sub_lab17.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
try:
    m._lab_build('wd', [f for t, f in m.LAB_VARIANTS if t == 'wd'][0])
    r = m._LAB_MODS['wd']
    s = repr(r)
    import re
    for line in str(r).splitlines():
        if 'error' in line.lower(): print(line[:300])
except Exception as e:
    print('EXC', repr(e)[:2000])
