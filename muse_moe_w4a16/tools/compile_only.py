import importlib.util, sys
sys.path.insert(0, '/work/muse_moe_w4a16')
for path in sys.argv[1:]:
    spec = importlib.util.spec_from_file_location('sub', path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m._module()
    print('compiled', path, flush=True)
