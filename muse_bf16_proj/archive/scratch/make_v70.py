# v70 = v69 (trimmed light-header build) + more candidates: unpooler m=16/32 wq with 2-way / 3-way cluster K split and a
# 4-slot W ring (256 / 384 CTAs: H100 unpooler m=32 17.8-17.9 vs 18.6-18.8), plus H200-only exploration candidates
# (rd ST=4 for qkv m=1 / o m=16). The instantiations live in src/rd.cu (RD_SMALLM) and the wq_body.cu default WQ_LIST.
# usage: python3 scratch/make_v70.py <out_tmpl> <cands_file>; then python3 src/mk2.py <out_tmpl> sub_v70.py
import subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
subprocess.run(['python3', root + 'scratch/make_v69.py', out, cands], check=True, cwd=root)
s = open(root + out).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:90]
    s = s.replace(old, new)
# two-stage tuning: the best three of the first pass are timed again together with three times the repetitions (the
# first pass is noisy at +-0.3 us on the H200 and many candidates sit within that of each other)
rep('''        ts = _time(gs)
        best = ok[min(range(len(ok)), key=lambda i: ts[i])]
        st["choice"][(layer, b)] = best
        print(f"[tune] {layer} m={b}: " + " | ".join(f"{c} {t * 1e3:.1f}" for c, t in zip(ok, ts)) + f" -> {best}", flush=True)''',
'''        ts = _time(gs)
        top = sorted(range(len(ok)), key=lambda i: ts[i])[:3]
        if len(top) > 1:
            ts2 = _time([gs[i] for i in top], reps=135)
            best = ok[top[min(range(len(top)), key=lambda j: ts2[j])]]
            fin = " | 2nd: " + " ".join(f"{ts2[j] * 1e3:.2f}" for j in range(len(top)))
        else:
            best, fin = ok[top[0]], ""
        st["choice"][(layer, b)] = best
        print(f"[tune] {layer} m={b}: " + " | ".join(f"{c} {t * 1e3:.1f}" for c, t in zip(ok, ts)) + fin + f" -> {best}", flush=True)''')
# rtc2 router (src/rtc2.cu) for m = 33 .. 256: cluster K split with consumer-issued refills and float4 owner pushes
rep('@@R8_CU@@\n', '@@R8_CU@@\n@@RTC2_CU@@\n')
rep('void r8_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t NW, int64_t OB);\n',
    'void r8_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t NW, int64_t OB);\n'
    'void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);\n')
rep('"rrc_run", "r8_run"]', '"rrc_run", "r8_run", "rtc2_run"]')
rep('''    if ch[0] == "rtw":
        tk, rd = st["rtw_sync"][ch]''', '''    if ch[0] == "rtc2":   # packed hi / lo of 64-expert tiles, cluster K split
        ext.rtc2_run(st["router_pk64"], x, out, ch[1], ch[2], ch[3], ch[4])
        return
    if ch[0] == "rtw":
        tk, rd = st["rtw_sync"][ch]''')
rep('''            if ch[0] == "rt2" and ("router", ch) not in st["plans"]:''', '''            if ch[0] == "rtc2" and "router_pk64" not in st:
                st["router_pk64"] = torch.stack([hi.view(4, 64, 128, 64).permute(0, 2, 1, 3), lo.view(4, 64, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64).to(dev)
            if ch[0] == "rt2" and ("router", ch) not in st["plans"]:''')
s = s.replace('Dense projections with losslessly compressed weights (v69)', 'Dense projections with losslessly compressed weights (v70)')
open(root + out, 'w').write(s)
print("v70: more candidates")
