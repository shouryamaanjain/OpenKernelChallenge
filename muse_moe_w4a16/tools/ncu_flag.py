import sys, runpy, importlib.util
flags = sys.argv[1].split(',') if sys.argv[1] else []
sys.argv = [sys.argv[0]] + sys.argv[2:]
_orig = importlib.util.spec_from_file_location
def patched(name, path, *a, **k):
    spec = _orig(name, path, *a, **k)
    if name == 'sub':
        loader = spec.loader; orig_exec = loader.exec_module
        def exec_module(m):
            orig_exec(m); m.EXTRA_FLAGS = flags
        loader.exec_module = exec_module
    return spec
importlib.util.spec_from_file_location = patched
runpy.run_path('/work/muse_moe_w4a16/tools/ncu_run.py', run_name='__main__')
