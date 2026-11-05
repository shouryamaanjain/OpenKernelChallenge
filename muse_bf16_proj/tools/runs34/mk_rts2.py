# exp46 = <src> + the rts cluster-free small-m router (src/rts.cu, agent_router4) re-added for router m=32 only.
# rts won its one H200 trial at m=32 (v102s: tuner 8.03 vs rqzc 8.7; picked) and was dropped on a single sample.
# 128 work CTAs (8 m64 W tiles x 16 K ranges of 8 k-blocks) + 4 zeroing CTAs, SS wgmma on the uncompressed hi / lo pack
# (st["router_pkz"], shared with rtz), FP32 red.add into the FP32 router output (no finalizer), rtw's epoch protocol.
#   python3 scratch/runs34/mk_rts2.py <src.py> <dst.py> <module>
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:100]); s = s.replace(old, new)
rts = open('src/rts.cu').read()
first = rts.split('\n', 1)[0]
assert first.startswith('#define RTS_LIST ')
rts = '#define RTS_LIST RTSL(32, 8, 0, 128) RTSL(32, 8, 0, 0)\n' + rts.split('\n', 1)[1]
assert 'void rts_run(' in rts and 'namespace rts {' in rts
sub1('\nnamespace rtzy {', '\n// ---- rts (agent_router4, src/rts.cu; re-added by scratch/runs34/mk_rts2.py for router m=32) ----\n' + rts + '\nnamespace rtzy {')
sub1('void rtz_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t RW, int64_t KBC, int64_t STG, int64_t NH, int64_t LDR, int64_t CL, int64_t ABL, int64_t OPT);',
     'void rtz_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t RW, int64_t KBC, int64_t STG, int64_t NH, int64_t LDR, int64_t CL, int64_t ABL, int64_t OPT);\n'
     'void rts_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t T, int64_t KBC, int64_t ABL, int64_t OPT);')
sub1('"rtz_run", "rtzy_run",', '"rtz_run", "rtzy_run", "rts_run",')
# _run branch (before rtz's)
i = s.index('\n    if ch[0] == "rtz":')
s = s[:i] + '''
    if ch[0] == "rts":    # ("rts", T, KBC, ABL, OPT): m <= T, cluster-free small-m router (src/rts.cu, mk_rts2.py)
        tk, rd = st["rtw_sync"][ch]
        ext.rts_run(st["router_pkz"], x, out, tk, rd, st["nodbg"], ch[1], ch[2], ch[3], ch[4])
        return''' + s[i:]
# prepare: per-configuration sync tensors + the hi / lo pack (shared with rtz / rtzy)
sub1('            if ch[0] in ("rtz", "rtzy") and ch not in st.setdefault("rtw_sync", {}):',
     '            if ch[0] in ("rtz", "rtzy", "rts") and ch not in st.setdefault("rtw_sync", {}):')
sub1('            if ch[0] in ("rtz", "rtzy") and "router_pkz" not in st:',
     '            if ch[0] in ("rtz", "rtzy", "rts") and "router_pkz" not in st:')
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
for c in [('rts', 32, 8, 0, 128), ('rts', 32, 8, 0, 0)]:
    if c not in cd[('router', 32)]: cd[('router', 32)] = list(cd[('router', 32)]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; router m=32:', cd[('router', 32)])
