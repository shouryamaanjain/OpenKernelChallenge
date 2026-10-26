import importlib.util, sys
spec = importlib.util.spec_from_file_location("pm", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
