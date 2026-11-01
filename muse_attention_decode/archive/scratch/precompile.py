# Compile a submission/probe file's CUDA module without running its import-time probe: exec everything before the
# final "try:" block, then call _module(). usage: python scratch/precompile.py FILE
import sys
src = open(sys.argv[1]).read()
cut = src.rfind("\ntry:\n")
g = {"__name__": "precompile"}
exec(compile(src[:cut] if cut > 0 else src, sys.argv[1], "exec"), g)
g["_module"]()
print("compiled", sys.argv[1])
