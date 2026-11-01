"""Copy a hybrid submission with extra -D flags appended to the external MAIN build: python scratch/mkdef.py in.py out.py -DX=1 [-DY=2]"""
import sys
s = open(sys.argv[1]).read()
old = '_X_MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_FWARM=64")'
assert s.count(old) == 1
extra = "".join(', "%s"' % f for f in sys.argv[3:])
s = s.replace(old, old[:-1] + extra + ")")
open(sys.argv[2], "w").write(s)
print("->", sys.argv[2], sys.argv[3:])
