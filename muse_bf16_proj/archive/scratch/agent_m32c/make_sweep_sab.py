# H200 sweep probe with the sab kernel (src/sab.cu): scratch/make_sweep.py (copied, not modified) + sab candidates
# ("sab", R, SG, WK, RG, S, OPT). The v84 template (or GEN) with CANDS replaced by the sweep; every other shape falls
# back to torch. sab diagnostics (OPT bits 2 / 16 / 32 / 64: not exact) are timed but never selected. Every sab
# candidate is also checked for exactness on probe rows aimed at escape columns ([sabx] lines).
# usage: python3 scratch/agent_m32c/make_sweep_sab.py <spec.py>   (spec defines NAME and CANDS)
#        -> scratch/agent_m32c/sw_<NAME>_probe.py (template scratch/agent_m32c/sw_<NAME>_tmpl.py)
import subprocess, sys, runpy, os
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
spec = runpy.run_path(sys.argv[1])
name, cands = spec['NAME'], spec['CANDS']
KB = {"qkv_gate": 128, "pooler": 128, "o": 16, "unpooler": 64}
KD = {"qkv_gate": 8192, "pooler": 8192, "o": 1024, "unpooler": 4096}
wq, rx, rd, sab = [], [], [], []
for (layer, m), cl in cands.items():
    for ch in cl:
        if ch[0] == "wq":    # ("wq", NT, NWG, CL, WS, XS, DP, KQ, SO[, XPF])
            _ws, _xs, _dp, _kq = ch[4], ch[5], ch[6], ch[7]
            assert not (_kq > 1 and (_ws % _kq or _xs % _kq)), f"unsafe wq config (ring % KQ: stale mbarrier parity): {ch}"
            assert not ((_dp % 20) >= 10 and (_dp % 20) // 10 + 1 == 2 and _kq == 4), f"unsafe wq config (UB2 + KQ4: wrong results): {ch}"
            t = f"X({ch[1]}, {ch[2]}, {ch[3]}, {ch[4]}, {ch[5]}, {ch[6]}, {ch[7]})"
            if t not in wq: wq.append(t)
        elif ch[0] == "rx":  # ("rx", MT, ST, WK, CS, WR)
            t = f"X({ch[1]}, {ch[2]}, {ch[3]}, {ch[4]}, {ch[5]}, {KB[layer] // (ch[4] * ch[3])})"
            if t not in rx: rx.append(t)
        elif ch[0] == "rd":  # ("rd", MT, ST, WK, CS, D9)
            d9 = ch[5]
            kuc = KB[layer] // (ch[4] * ch[3]) if (d9 >> 5) & 1 else 0
            t = f"RDX({ch[1]}, {ch[2]}, {ch[3]}, {ch[4]}, {kuc}, {d9})"
            if t not in rd: rd.append(t)
        elif ch[0] == "sab":  # ("sab", R, SG, WK, RG, S, OPT)
            R_, SG_, WK_, RG_, S_, OPT_ = ch[1:]
            Q_ = KD[layer] // 32
            if OPT_ & 1024:   # uneven K split: KG = the largest warp share; every warp needs >= SG groups
                KG_ = ((Q_ + S_ - 1) // S_ + WK_ - 1) // WK_
                assert (Q_ // S_) // WK_ >= SG_, ch
            else:
                KG_ = KD[layer] // (S_ * WK_ * 32)
                assert KD[layer] % (S_ * WK_ * 32) == 0 and KG_ >= SG_, ch
            assert not (OPT_ & 8192), "kdyn candidates are not wired into the sweep"
            t = f"X({R_}, {SG_}, {WK_}, {RG_}, {S_}, {KG_}, {OPT_})"
            if t not in sab: sab.append(t)
tmpl = f'scratch/agent_m32c/sw_{name}_tmpl.py'
GEN = os.environ.get("GEN", "make_v84.py")
subprocess.run(['python3', root + 'scratch/' + GEN, tmpl, 'scratch/v72_cands.txt'], check=True, cwd=root)
s = open(root + tmpl).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


i = s.index('CANDS = {')
j = s.index('\n}\n', i) + 3
s = s[:i] + 'CANDS = {\n' + ''.join(f'    {k!r}: {v!r},\n' for k, v in cands.items()) + '}\n' + s[j:]
defs = '#define WQ_LIST(X) ' + (' '.join(wq) if wq else 'X(32, 1, 2, 4, 4, 2, 1)') + '\n'
defs += '#define RX_LIST(X) ' + (' '.join(rx) if rx else 'X(4, 1, 4, 1, 4, 4)') + '\n'
defs += '#define SAB_LIST(X) ' + (' '.join(sab) if sab else 'X(8, 4, 8, 1, 1, 16, 0)') + '\n'
if rd: defs += '#define RD_XLIST ' + ' '.join(rd) + '\n'
k = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
s = s[:k] + '\n' + defs + s[k:]
# sab: source, bindings
rep('@@RRZ_CU@@\n', '@@RRZ_CU@@\n@@SAB_CU@@\n')
rep('int64_t wq_maxclusters(int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS);\n"""',
    'int64_t wq_maxclusters(int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS);\n'
    'void sab_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t R, int64_t SG, int64_t WK, int64_t RG, int64_t S, int64_t OPT);\n'
    'int64_t sab_smem(int64_t R, int64_t SG, int64_t WK, int64_t RG, int64_t S, int64_t OPT);\n"""')
rep('"rtws_run", "rrz_run"]', '"rtws_run", "rrz_run", "sab_run", "sab_smem"]')
# sab host code (packer) after _d9
SAB_PY = open(root + 'scratch/agent_m32c/sabpack.py').read()
SAB_PY = SAB_PY[SAB_PY.index('def sab_chunks('):]
rep('\ndef compress_r8(w, d9):', '\n' + SAB_PY + '\n\ndef compress_r8(w, d9):')
# _run dispatch
rep('''    if ch[0] == "cublas":
        torch.mm(x, st[layer][:n].t(), out=out)
        return''', '''    if ch[0] == "cublas":
        torch.mm(x, st[layer][:n].t(), out=out)
        return
    if ch[0] == "sab":    # ("sab", R, SG, WK, RG, S, OPT)
        u_, e_, b_ = st["plans"][(layer, ch)]
        ext.sab_run(u_, x, out, e_, b_, ch[1], ch[2], ch[3], ch[4], ch[5], ch[6])
        return''')
# prepare: sab units / records (cached per packing)
rep('''                  key = (name + ("_s" if sliced else ""), ch)
                  if ch[0] == "og":''', '''                  key = (name + ("_s" if sliced else ""), ch)
                  if ch[0] == "sab":
                      assert not sliced
                      pkk = ("sabpk", name, ch[1], ch[3], ch[4], ch[5], bool(ch[6] & 128), bool(ch[6] & 256), bool(ch[6] & 1024), bool(ch[6] & 2048))
                      if pkk not in st:
                          st[pkk] = sab_pack(w, ch[1], ch[3], ch[4], ch[5], desc=bool(ch[6] & 128), xrot=bool(ch[6] & 256),
                                             uneven=bool(ch[6] & 1024), ein=bool(ch[6] & 2048))
                      pk_ = st[pkk]
                      st["plans"][key] = (pk_["units"], pk_["esc"], pk_["base"])
                      continue
                  if ch[0] == "og":''')
# selection: never pick an rd bit-27 or sab diagnostic candidate
rep("top = sorted(range(len(ok)), key=lambda i: ts[i])[:3]",
    "top = sorted([i for i in range(len(ok)) if not (ok[i][0] == 'rd' and len(ok[i]) > 5 and (ok[i][5] >> 27) & 1) and not (ok[i][0] == 'sab' and ok[i][6] & 114)], key=lambda i: ts[i])[:3]")
# exactness of the sab candidates: probe rows (one power-of-two entry) at escape columns must equal the weight column
rep('''    _get_ext()
''', '''    _get_ext()
    for (layer, b), cands in CANDS.items():
        w_ = weights[layer]
        n_ = w_.shape[0]
        K_ = w_.shape[1]
        ecols = (torch.argsort(w_.float().abs().flatten())[:4 * b] % K_).tolist()
        gx = torch.Generator(device=dev).manual_seed(7)
        xq = torch.randn((b, K_), generator=gx, device=dev)
        for i_ in range(0, b, 2):
            c_ = ecols[i_ // 2] if (i_ // 2) % 2 == 0 else int(torch.randint(K_, (1,), generator=gx, device=dev))
            xq[i_] = 0
            xq[i_, c_] = 2.0 ** (3 + i_ % 5) * (1 if i_ % 3 else -1)
        xq = xq.to(torch.bfloat16)
        rq = xq.double() @ w_.double().t()
        prow = ((xq != 0).sum(1) == 1).nonzero().flatten()
        for ch in cands:
            if ch[0] != "sab" or (ch[6] & 114):
                continue
            oq = torch.empty((b, n_), dtype=torch.bfloat16, device=dev)
            try:
                _run(st, layer, ch, xq, oq); torch.cuda.synchronize()
                ex_ = bool(torch.equal(oq[prow], rq[prow].to(torch.bfloat16)))
                er_ = float((oq.double() - rq).norm() / rq.norm())
                _TL.append(f"[sabx] {layer} m={b} {ch}: probe rows {len(prow)} exact {ex_} err {er_:.2e}")
            except Exception as e_:
                _TL.append(f"[sabx] {layer} m={b} {ch}: FAILED {str(e_)[:80]}")
            print(_TL[-1], flush=True)
''')
# sab diagnostics compute wrong outputs on purpose: time them anyway
rep('            if not err < tol:', '            if not err < tol and not (ch[0] == "sab" and ch[6] & 114):')
# keep every [tune] line and print them all again when the process exits (the judge keeps the last 16000 chars)
rep('print(f"[tune] {layer} m={b}: " + " | ".join(f"{c} {t * 1e3:.1f}" for c, t in zip(ok, ts)) + fin + f" -> {best}", flush=True)',
    '_TL.append(f"[tune] {layer} m={b}: " + " | ".join(f"{c} {t * 1e3:.2f}" for c, t in zip(ok, ts)) + fin + f" -> {best}"); print(_TL[-1], flush=True)')
k0 = s.index('def prepare(')
s = s[:k0] + '_TL = []\nimport atexit as _ae\n_ae.register(lambda: print("\\n".join(["[TUNE-END]"] + _TL), flush=True))\n\n\n' + s[k0:]
rep('load_inline("muse_proj_v56"', f'load_inline("muse_sw_{name}"')
for v_ in ('v72', 'v74', 'v77', 'v78', 'v79', 'v84'):
    s = s.replace(f'Dense projections with losslessly compressed weights ({v_})', f'Sweep probe {name} ({v_} base)')
open(root + tmpl, 'w').write(s)
subprocess.run(['python3', root + 'src/mk2.py', tmpl, f'scratch/agent_m32c/sw_{name}_probe.py'], check=True, cwd=root)
print(f"scratch/agent_m32c/sw_{name}_probe.py: {sum(len(v) for v in cands.values())} candidates on {len(cands)} shapes; wq {len(wq)}, rx {len(rx)}, rd {len(rd)}, sab {len(sab)} instantiations")
