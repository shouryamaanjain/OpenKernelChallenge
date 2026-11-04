# Per-kernel SASS identity between two built extensions: python3 sasscmp.py A.so B.so
import subprocess, sys, re, hashlib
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
        s = re.sub(r"/\*[0-9a-f]{4,}\*/", "", line).strip()   # strip addresses
        if s and not s.startswith("....") : buf.append(s)
    if name: out[name] = buf
    return {k: hashlib.md5("\n".join(v).encode()).hexdigest() for k, v in out.items()}
a, b = funcs(sys.argv[1]), funcs(sys.argv[2])
same = [k for k in a if k in b and a[k] == b[k]]
diff = [k for k in a if k in b and a[k] != b[k]]
new = [k for k in b if k not in a]
gone = [k for k in a if k not in b]
print(f"identical {len(same)}  differ {len(diff)}  new {len(new)}  gone {len(gone)}")
for k in diff: print("DIFF", k[:200])
for k in new: print("NEW ", k[:200])
for k in gone: print("GONE", k[:200])
