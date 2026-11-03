"""dump the SASS of the external MAIN build (v248) and print the region around the gather's x loads"""
import sys, importlib.util, subprocess, re
spec = importlib.util.spec_from_file_location("m", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sfx = ("-DOKC_PRMTSC=1",)
d = tuple(m._X__main_defines(sfx)) + sfx
ext = m._X__ext(d)
sass = subprocess.run(["cuobjdump", "-sass", ext.__file__], capture_output=True, text=True).stdout
open("/work/muse_moe_w4a16/scratch/v248_main.sass", "w").write(sass)
print(len(sass.splitlines()))
