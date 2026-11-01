# Build <dst> = <src: sub_v120.py> + MQL (mq ABL bit 2048): for KPW == 1 configs (P >= Q, P % Q == 0) the consumer's
# per-k-block slot / phase / qpos come from per-warp constants and two running counters instead of the divisions of
# (kb - kb_begin) (~28 index instructions per k-block in the pooler m=32 pick's SASS). For warp phase ph and iteration it:
# qpos = ph % Q, slot = (ph / Q) NSG + it % NSG, parity = (it / NSG) & 1 (exact identities when P = NG Q).
# probe mode (default): [diag] base vs MQL twin for the mq candidates (out of CANDS); --cands: twins into CANDS.
#   python3 scratch/runs31/mk_probe_mql.py scratch/runs31/sub_v120.py scratch/runs31/probe_mql.py muse_proj_mql
import re, sys, ast
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
CANDS_MODE = '--cands' in sys.argv
src = open(SRC).read()
MB = 2048
a = src.index('namespace mq {')
b = src.index('}  // namespace mq', a)
mq = src[a:b]


def sub1(old, new, cnt=1):
    global mq
    assert mq.count(old) == cnt, (mq.count(old), old[:120])
    mq = mq.replace(old, new)


sub1('''  for (int kb = kb_begin + ph; kb < kb_end; kb += P, it++) {
    const int s = (kb - kb_begin) / Q, u = s / CF::NG, slot = (s % CF::NG) * CF::NSG + u % CF::NSG;
    const int qpos = (kb - kb_begin) % Q;
    const bool first_in_slot = CF::KPW == 1 || qpos < P, last_in_slot = CF::KPW == 1 || qpos + P >= Q || kb + P >= kb_end;
    if (first_in_slot) mbar_wait(bar_full + slot * 8, (u / CF::NSG) & 1);''',
     '''  // MQL (ABL 2048, KPW == 1 with P = NG Q): slot / parity / qpos from per-warp constants and running counters
  constexpr bool MQL = (ABL & 2048) && P >= Q && P % Q == 0;
  const int qpos_l = ph % Q, slot0_l = (ph / Q) * CF::NSG;
  int sub_l = 0;
  uint32_t par_l = 0;
  for (int kb = kb_begin + ph; kb < kb_end; kb += P, it++) {
    int slot, qpos;
    uint32_t parity;
    if constexpr (MQL) {
      slot = slot0_l + sub_l; qpos = qpos_l; parity = par_l;
      if (++sub_l == CF::NSG) { sub_l = 0; par_l ^= 1u; }
    } else {
      const int s = (kb - kb_begin) / Q, u = s / CF::NG;
      slot = (s % CF::NG) * CF::NSG + u % CF::NSG;
      qpos = (kb - kb_begin) % Q;
      parity = (uint32_t)((u / CF::NSG) & 1);
    }
    const bool first_in_slot = CF::KPW == 1 || qpos < P, last_in_slot = CF::KPW == 1 || qpos + P >= Q || kb + P >= kb_end;
    if (first_in_slot) mbar_wait(bar_full + slot * 8, parity);''')
src = src[:a] + mq + src[b:]

BASES = {('pooler', 32): [('mq', 4, 1, 8, 2, 8, 1, 256), ('mq', 4, 1, 8, 4, 6, 1, 256)],
         ('unpooler', 16): [('mq', 2, 2, 6, 2, 6, 1, 256)]}
ml = re.search(r'^#define MQ_LIST\(X\) (.*)$', src, re.M)
ents = re.findall(r'X\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', ml.group(1))
have = set(ents)
newe = []
for bl in BASES.values():
    for c in bl:
        e0 = tuple(str(v) for v in c[1:8]) + ('1',)
        assert e0 in have, ('no MQ_LIST entry for', c)
        e1 = tuple(str(v) for v in c[1:7]) + (str(c[7] | MB), '1')
        if e1 not in have and e1 not in newe:
            newe.append(e1)
src = src.replace(ml.group(0), ml.group(0) + ' ' + ' '.join('X(' + ', '.join(e) + ')' for e in newe), 1)

if CANDS_MODE:
    k = src.index("\nCANDS = {")
    e = src.index("\n}\n", k)
    cd = ast.literal_eval(src[k + len("\nCANDS = "):e + 2])
    for key, bl in BASES.items():
        for base in bl:
            tw = base[:7] + (base[7] | MB,)
            if tw not in cd[key]:
                cd[key] = list(cd[key]) + [tw]
    lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
    src = src[:k + 1] + "\n".join(lines) + src[e + 2:]
else:
    HOOK = r'''
MQL_DIAG = ''' + repr([(k[0], k[1], c) for k, bl in BASES.items() for c in bl]) + r'''


def _mql_diag(st, weights):
    """[diag] H200: same-run time of an mq candidate vs its MQL twin (lean slot indexing)."""
    dev = weights["qkv_gate"].device
    for (layer, m, base) in MQL_DIAG:
        try:
            N, K = weights[layer].shape
            tw = base[:7] + (base[7] | ''' + str(MB) + r''',)
            st["plans"][(layer, tw)] = st["plans"][(layer, base)]
            chs = [base, tw]
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            outs = [torch.empty(m, N, device=dev, dtype=torch.bfloat16) for _ in chs]
            for c, o in zip(chs, outs):
                _run(st, layer, c, x, o)
            torch.cuda.synchronize()
            ex = torch.equal(outs[0], outs[1])
            gs = [_graph(lambda ch=ch, o=o: _run(st, layer, ch, x, o)) for ch, o in zip(chs, outs)]
            ts = _time(gs, reps=401)
            pk = st["choice"].get((layer, m))
            print(f"[diag] {layer} m={m}: {base} {ts[0] * 1e3:.2f} | MQL {(ts[1] - ts[0]) * 1e3:+.2f} | exact {ex} | pick {pk}", flush=True)
            del gs
        except Exception as e_:
            print(f"[diag] {layer} m={m} failed: {str(e_)[:160]}", flush=True)

'''
    i = src.index('\ndef prepare(')
    src = src[:i] + '\n' + HOOK + src[i:]
    old = '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st
'''
    assert src.count(old) == 1
    src = src.replace(old, '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    try:
        _mql_diag(st, weights)
    except Exception as _e:
        print(f"[diag] failed: {str(_e)[:120]}", flush=True)
    return st
''')
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src), 'MQ_LIST +', len(newe), 'cands mode' if CANDS_MODE else 'probe mode')
