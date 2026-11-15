# Shared-memory wavefront model: 32 banks x 4 B. Accesses of W bytes per lane are split into phases of
# 128/W lanes (32-bit: 32 lanes, 64-bit: 16, 128-bit: 8); a phase costs max over banks of the number of DISTINCT
# 4-byte words mapped to that bank (same word = broadcast). ldmatrix: each 8x8 matrix = its 8 row addresses (16 B).
def wavefronts(addrs, width):
    per = 128 // width
    tot = 0; worst = 1
    for ph in range(0, 32, per):
        words = set()
        for a in addrs[ph:ph + per]:
            if a is None: continue
            for b in range(0, width, 4): words.add((a + b) // 4)
        cnt = {}
        for w in words: cnt[w % 32] = cnt.get(w % 32, 0) + 1
        d = max(cnt.values()) if cnt else 0
        tot += d; worst = max(worst, d)
    return tot, worst
def report(name, addrs, width, ideal=None):
    t, w = wavefronts(addrs, width)
    print(f'{name:60s} width={width:3d} wavefronts={t} worst_phase_degree={w}' + (f' ideal={ideal}' if ideal else ''))
    return t, w
KT = 4096
def gather_cur(warp, k):
    out = []
    for lane in range(32):
        fc = lane & 7; ftk = 4 * warp + (lane >> 3); tk = ftk + 16 * k
        out.append((fc >> 2) * KT + tk * 64 + (((fc & 3) ^ ((tk >> 1) & 3)) << 4))
    return out
def gather_new(warp, k):
    out = []
    for lane in range(32):
        fc = ((lane >> 3) & 1) * 4 + (lane & 3); ftk = 4 * warp + 2 * (lane >> 4) + ((lane >> 2) & 1); tk = ftk + 16 * k
        out.append((fc >> 2) * KT + tk * 64 + (((fc & 3) ^ ((tk >> 1) & 3)) << 4))
    return out
def gather_cov(f):
    s = set()
    for w in range(4):
        for k in range(4):
            for a in f(w, k): s.add(a)
    return s
if __name__ == '__main__':
    print('# verify_attention attn8 / attn8w producer, per tile (4 warps x 4 k x {K,V})')
    tc = sum(wavefronts(gather_cur(w, k), 16)[0] for w in range(4) for k in range(4))
    tn = sum(wavefronts(gather_new(w, k), 16)[0] for w in range(4) for k in range(4))
    report('LDGSTS.128 gather, current lane map (warp0,k0)', gather_cur(0, 0), 16, 4)
    report('LDGSTS.128 gather, remapped (warp0,k0)', gather_new(0, 0), 16, 4)
    print(f'   per tile per (K or V): current {tc} wavefronts, remapped {tn}, ideal {16*4}; same byte set: {gather_cov(gather_cur)==gather_cov(gather_new)}')
    # global side: (token, byte range) set per warp-instruction identical?
    def gsrc(f_map, warp, k):
        r = []
        for lane in range(32):
            if f_map == 'cur': fc = lane & 7; tk = 4 * warp + (lane >> 3) + 16 * k
            else: fc = ((lane >> 3) & 1) * 4 + (lane & 3); tk = 4 * warp + 2 * (lane >> 4) + ((lane >> 2) & 1) + 16 * k
            r.append((tk, fc))
        return sorted(r)
    print('   global (token, 16B chunk) set per warp-instruction unchanged:', all(gsrc('cur', w, k) == gsrc('new', w, k) for w in range(4) for k in range(4)))
    # LDSM.T (V landing) and STSM (V^T)
    for warp in range(4):
        for ui in range(2):
            u = 2 * warp + ui; kb = 16 * (u & 3); cd = 2 * (u >> 2)
            la = []; sa = []
            for lane in range(32):
                sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1); sc = cd + (lane >> 4)
                la.append(sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4))
                n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7); dc = kb >> 4
                sa.append(n * 64 + ((dc ^ ((n >> 1) & 3)) << 4))
            if warp == 0 and ui == 0:
                report('LDSM.16.MT88.4 V landing (warp0 ui0)', la, 16, 4)
                report('STSM.16.M88.4 V^T (warp0 ui0)', sa, 16, 4)
            assert wavefronts(la, 16)[0] == 4 and wavefronts(sa, 16)[0] == 4
    print('   LDSM.T / STSM: all 8 (warp, ui) conflict-free')
    # attn8 idx loads (LDS.32 x4) and attn8w (LDS.128)
    report('attn8 idx LDS.32 (k=0)', [4 * (4 * 0 + (l >> 3)) for l in range(32)], 4, 1)
    report('attn8w idx LDS.128', [16 * (4 * 0 + (l >> 3)) for l in range(32)], 16, 4)
    # lean8s
    report('lean8s MRG STS.128 (lane stride 144 B)', [l * 144 for l in range(32)], 16, 4)
    report('lean8s RXd LDS.64 owner merge (per sidx)', [4 * ((l & 3) * 16 + (l >> 2) * 2) for l in range(32)], 8, 2)
    report('lean8s K16 STS.128 (2gc)', [(16 * 0 + (l >> 2)) * 128 + (((2 * (l & 3)) ^ ((l >> 2) & 7)) << 4) for l in range(32)], 16, 4)
    report('lean8s/prep sct cs4 LDS.128 (lane u stride 32 B)', [32 * (l & 7) for l in range(32)], 16, 4)
    report('router_gemm x_s LDS.32 (2 addresses/warp)', [4 * (l >> 4) for l in range(32)], 4, 1)
    report('router_gemm red STS.128', [16 * ((l >> 4) * 8 * 16 + (l & 15)) for l in range(32)], 16, 4)
