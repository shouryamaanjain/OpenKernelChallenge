# compile-check only: the patched decode-layer UK module under a private name (no GPU work)
import importlib.util, sys, time
spec = importlib.util.spec_from_file_location('dl', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
t0 = time.time(); m = M._uk_mod(); print('UK_BUILD_OK', round(time.time() - t0), 's', m)
