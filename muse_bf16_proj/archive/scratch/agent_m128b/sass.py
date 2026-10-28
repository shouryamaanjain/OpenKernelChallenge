# dump SASS of scratch/agent_m128b/build/wqx_pc.o for the kernel whose name contains argv[1]; with argv[2] == "all"
# print every instruction, else only HGMMA / WARPGROUP / barriers / branches / local memory
import sys, re, subprocess
B = '/work/muse_bf16_proj/scratch/agent_m128b/build/'
txt = subprocess.run(['cuobjdump', '-sass', B + 'wqx_pc.o'], capture_output=True, text=True).stdout
open(B + 'wqx_pc.sass', 'w').write(txt)
for f in re.split(r'\n\s*Function : ', txt)[1:]:
    name = f.split('\n', 1)[0]
    if sys.argv[1] not in name: continue
    lines = [l for l in f.split('\n') if re.match(r'\s+/\*[0-9a-f]{4}\*/', l)]
    print(name, len(lines), "instructions")
    lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    hi = int(sys.argv[4]) if len(sys.argv) > 4 else len(lines)
    for i, l in enumerate(lines):
        if i < lo or i > hi: continue
        if (len(sys.argv) > 2 and sys.argv[2] == 'all') or re.search(r'HGMMA|STL|LDL|WARPGROUP|BAR\.|SYNCS|UCGABAR|MEMBAR|BRA|EXIT|SETMAXREG|DEPBAR', l):
            print(i, l.strip()[:160])
