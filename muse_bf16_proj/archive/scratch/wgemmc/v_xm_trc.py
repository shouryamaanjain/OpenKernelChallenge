# XM + trace stamps (harness only)
import os, importlib.util
def _load(n):
    spec = importlib.util.spec_from_file_location(n, os.path.join(os.path.dirname(os.path.abspath(__file__)), n + ".py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def patch(cu):
    cu = _load("v_xm").patch(cu)
    return _load("v_trace").patch(cu)
