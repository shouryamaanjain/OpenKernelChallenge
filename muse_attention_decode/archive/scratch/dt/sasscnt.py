# SASS identity ignoring names: python3 sasscnt.py A.so B.so -> per-kernel hashes; reports B kernels whose SASS is not in A
import subprocess, sys, re, hashlib, collections
def funcs(so):
    txt = subprocess.run(f"cuobjdump -sass {so} | c++filt", shell=True, capture_output=True, text=True).stdout
    out, name, buf = {}, None, []
    for line in txt.splitlines():
        m = re.match(r"\s*Function : (.*)", line)
        if m:
            if name: out[name] = buf
            name, buf = m.group(1).strip(), []
            continue
        if name is None: continue
        s = re.sub(r"/\*[0-9a-f]{4,}\*/", "", line).strip()
        if s and not s.startswith("...."): buf.append(s)
    if name: out[name] = buf
    return {k: hashlib.md5("\n".join(v).encode()).hexdigest() for k, v in out.items()}
a, b = funcs(sys.argv[1]), funcs(sys.argv[2])
ha = collections.Counter(a.values())
newk = [k for k, h in b.items() if ha[h] == 0]
print(f"A {len(a)} kernels, B {len(b)} kernels, B kernels with SASS not in A: {len(newk)}")
for k in newk: print("  ", k[:230])
