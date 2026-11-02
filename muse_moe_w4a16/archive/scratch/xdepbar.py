import sys, importlib.util, subprocess, re, collections
spec = importlib.util.spec_from_file_location("m", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sfx = ("-DOKC_PRMTSC=1",)
d = tuple(m._X__main_defines(sfx)) + sfx
so = m._X__ext(d).__file__
sass = subprocess.run(["cuobjdump", "-sass", so], capture_output=True, text=True).stdout
c = collections.Counter(re.findall(r"DEPBAR[^;]*", sass))
print(sys.argv[1].split('/')[-1], dict(c.most_common(6)), "HGMMA", len(re.findall(r"HGMMA", sass)))
