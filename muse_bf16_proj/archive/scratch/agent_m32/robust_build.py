# pre-build robust.py's private extension for a submission (no GPU lock needed): python robust_build.py <sub.py>
import importlib.util, os, sys, time
from torch.utils.cpp_extension import load_inline as _li
sub_path = sys.argv[1]
spec = importlib.util.spec_from_file_location('subm', sub_path); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
tag = os.path.basename(sub_path).replace('.py', '').replace('.', '_')
M.load_inline = lambda name, **kw: _li("m32rob_" + tag, **kw)
t = time.time(); M._get_ext(); print(f"built m32rob_{tag} in {time.time() - t:.0f}s")
