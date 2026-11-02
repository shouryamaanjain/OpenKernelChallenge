s = open('sub_xlab65.py').read()
old = """_XLAB_VARIANTS = [('dbg', ['-DOKC_DEBUG=1']), ('useg', ['-DOKC_DEBUG=1', '-DOKC_USEG=1']), ('ft32', ['-DOKC_FT_T=32'])]
_XLAB_SEEDS = [(32, 41001), (32, 41002), (32, 41003), (64, 31005), (128, 20221), (128, 31001), (128, 31002), (256, 20059), (256, 31003), (256, 31004), (192, 31006),
               (384, 31007)]"""
assert s.count(old) == 1
s = s.replace(old, """_XLAB_VARIANTS = [('dbg', ['-DOKC_DEBUG=1']), ('useg', ['-DOKC_DEBUG=1', '-DOKC_USEG=1'])]
_XLAB_SEEDS = [(32, 41001), (32, 41002), (32, 41003), (32, 41004), (32, 41005)]""")
drop = ['print(f"    seg 0     :', "print(f\"    {'first-ntt' if fn else 'repeat   '} (not seg 0)",
        'print(f"    flush kind {k}:', "print(f\"    {'split' if sp else 'whole'}:", 'print("    B latest: "',
        "print(f\"    phase {'AB'[pb]} segment ends (wg0)"]
lines = s.split('\n')
out, i, nd = [], 0, 0
while i < len(lines):
    l = lines[i]
    if any(l.strip().startswith(p) for p in drop):
        ind = l[:len(l) - len(l.lstrip())]
        depth = l.count('(') - l.count(')')
        j = i
        while depth > 0:
            j += 1
            depth += lines[j].count('(') - lines[j].count(')')
        out.append(ind + 'pass')
        nd += 1
        i = j + 1
        continue
    out.append(l)
    i += 1
s = '\n'.join(out)
compile(s, 'sub_xlab71.py', 'exec')
open('sub_xlab71.py', 'w').write(s)
print('dropped prints:', nd)
