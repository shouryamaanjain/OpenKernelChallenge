# Round-2 sweep generator: for each shape, the winners of the merged H200 data (scratch/v73_cands.txt or any cands
# file) plus neighbouring configurations of their kernel family, written as a sweep spec for scratch/make_sweep.py.
# usage: neighbors.py <cands_file> <out_spec.py> <NAME> <layer:m> [<layer:m> ...]
import ast, sys
cfile, outp, name, shapes = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
src = open(cfile).read()
cands = ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
SMEM = 232448


def wq_smem(NT, NWG, CL, WS, XS, KQ):
    NCW = NWG * 4
    XT, WB = NT * 128, NCW * 1536
    RECS = KQ * NCW * 160
    WPART = 32 * (NT // 2) * 4
    NOWN = (NCW + CL - 1) // CL
    PW = CL > NCW
    NPT = NCW * (NT // 8)
    NOWNP = (NPT + CL - 1) // CL
    RECVB = ((CL - 1) * NOWNP * 512 if PW else (CL - 1) * NOWN * WPART) if CL > 1 else 0
    return 1024 + XS * XT + WS * WB + RECS + RECVB + (2 * XS + 2 * WS + 2) * 8 + 16


def wq_nb(ch):
    out = []
    NT, NWG, CL, WS, XS, DP, KQ, SO = ch[1:9]
    XPF = ch[9] if len(ch) > 9 else 0
    for ws in (WS - 1, WS, WS + 1, WS + 2):
        for xs in (XS - 1, XS, XS + 2):
            for xpf in (0, 1):
                if ws < 2 or xs < 2:
                    continue
                if KQ > 1 and (ws % KQ or xs % KQ):   # stale mbarrier parity (crash) otherwise
                    continue
                if wq_smem(NT, NWG, CL, ws, xs, KQ) > SMEM:
                    continue
                c = ("wq", NT, NWG, CL, ws, xs, DP, KQ, SO) + ((1,) if xpf else ())
                out.append(c)
    return out


def rd_nb(ch):
    MT, ST, WK, CS, code = ch[1:6]
    out = [ch]
    for st in (1, 2, 4):
        if st != ST:
            out.append(("rd", MT, st, WK, CS, code))
    out.append(("rd", MT, ST, WK, CS, code ^ (1 << 20)))          # x L2 prefetch on / off
    if not (code >> 3) & 3:
        out.append(("rd", MT, 1, WK, CS, (code & ~(3 << 3)) | (2 << 3) | 4))   # cp.async ring CP 2 + occupancy cap
    return out


def rx_nb(ch):
    MT, ST, WK, CS, WR = ch[1:6]
    out = [ch]
    for st in (1, 2):
        if st != ST:
            out.append(("rx", MT, st, WK, CS, WR))
    for wk, wr in ((WK * 2, WR // 2), (WK // 2, WR * 2)):
        if wk >= 1 and wr >= 1 and wk * wr * 32 <= 1024:
            out.append(("rx", MT, ST, wk, CS, wr))
    return out


spec = {}
for sh in shapes:
    layer, m = sh.split(':')
    key = (layer, int(m))
    pool = []
    for ch in cands.get(key, []):
        nb = {"wq": wq_nb, "rd": rd_nb, "rx": rx_nb}.get(ch[0], lambda c: [c])(ch)
        for c in [ch] + nb:
            if c not in pool:
                pool.append(c)
    spec[key] = pool[:24]
with open(outp, 'w') as f:
    f.write(f'# round-2 sweep around {cfile}\nNAME = "{name}"\nCANDS = {{\n')
    for k, v in spec.items():
        f.write(f'    {k!r}: {v!r},\n')
    f.write('}\n')
print(outp, {k: len(v) for k, v in spec.items()})
