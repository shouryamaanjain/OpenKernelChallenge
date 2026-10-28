#!/bin/bash
# dump SASS of /tmp/wqg_pc.o (built by ptxcheck.sh) for the kernel matching $1; print line numbers of HGMMA / STL / LDL / BAR
cd /tmp
cuobjdump -sass /tmp/wqg_pc.o > /tmp/wqg_pc.sass
python3 - "$1" << 'PY'
import sys, re
txt = open('/tmp/wqg_pc.sass').read()
funcs = re.split(r'\n\s*Function : ', txt)
for f in funcs[1:]:
    name = f.split('\n', 1)[0]
    if sys.argv[1] not in name: continue
    lines = [l for l in f.split('\n') if re.match(r'\s+/\*[0-9a-f]{4}\*/', l)]
    print(name, len(lines), "instructions")
    for i, l in enumerate(lines):
        if re.search(r'HGMMA|STL|LDL|WARPGROUP|BAR\.|SYNCS|UCGABAR|MEMBAR|BRA|EXIT|SETMAXREG', l):
            print(i, l.strip()[:150])
PY
