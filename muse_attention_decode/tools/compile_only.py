# Compile a submission's extension without running it (no GPU work).
import importlib.util, sys
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
impl._module()
print("compiled", sys.argv[1])
