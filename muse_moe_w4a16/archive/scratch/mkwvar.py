"""Make a hybrid submission variant with extra external-kernel (W path) defines appended to _X_MAIN_DEFINES.
usage: python scratch/mkwvar.py in.py out.py "-DOKC_X=1 -DOKC_Y=2" """
import sys
s = open(sys.argv[1]).read()
extra = tuple(sys.argv[3].split())
old = '_X_MAIN_DEFINES = ("-DOKC_NW=16"'
assert s.count(old) == 1
i = s.index(old); j = s.index(")", i)
tup = s[i + len("_X_MAIN_DEFINES = "):j + 1]
new_tup = tup[:-1] + "".join(f', "{d}"' for d in extra) + ")"
s = s[:i] + "_X_MAIN_DEFINES = " + new_tup + s[j + 1:]
open(sys.argv[2], "w").write(s)
print(sys.argv[2], "_X_MAIN_DEFINES =", new_tup)
