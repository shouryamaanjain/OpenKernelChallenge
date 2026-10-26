# v72 = v71 + rx candidates (src/rx.cu: rd with the CTA's x slice resident in shared memory, TMA at t = 0, B fragments by
# LDS; same units / escape records as rd). Candidate ("rx", MT, ST, WK, CS, WR).
# usage: python3 scratch/make_v72.py <out_tmpl> <cands_file>; then python3 src/mk2.py <out_tmpl> sub_v72.py
import subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
subprocess.run(['python3', root + 'scratch/make_v71.py', out, cands], check=True, cwd=root)
s = open(root + out).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:90]
    s = s.replace(old, new)
rep('@@RTC2_CU@@\n', '@@RTC2_CU@@\n@@RX_CU@@\n')
rep('void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);\n',
    'void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);\n'
    'void rx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t WR);\n')
rep('"r8_run", "rtc2_run"]', '"r8_run", "rtc2_run", "rx_run"]')
rep('''    elif ch[0] == "ok":
        ext.ok_run(''', '''    elif ch[0] == "rx":   # rd units and records, x resident in shared memory
        ext.rx_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{ch[5]}" + ("_s" if sliced else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], ch[5])
    elif ch[0] == "ok":
        ext.ok_run(''')
rep('''                elif ch[0] == "rd":
                    WK_, CS_ = ch[3], ch[4]
                    KU_ = KB // CS_ // WK_
                    assert KU_ * CS_ * WK_ == KB
                    WR_ = 1 << (((ch[5] if len(ch) > 5 else 0) >> 11) & 3)''', '''                elif ch[0] in ("rd", "rx"):
                    WK_, CS_ = ch[3], ch[4]
                    KU_ = KB // CS_ // WK_
                    assert KU_ * CS_ * WK_ == KB
                    WR_ = ch[5] if ch[0] == "rx" else 1 << (((ch[5] if len(ch) > 5 else 0) >> 11) & 3)''')

# robustness for other weights (final review reruns on held-out data): a candidate whose preparation fails (e.g. more
# escape records in a warp than its plan holds) is skipped instead of failing prepare(), and a shape left without any
# working candidate falls back to torch in kernel_fn
lines = s.split('\n')
i0 = next(i for i, l in enumerate(lines) if l == '            for ch in cands:' and 'key = (name + ("_s" if sliced else ""), ch)' in lines[i + 1])
j = i0 + 1
while j < len(lines) and (lines[j].strip() == '' or len(lines[j]) - len(lines[j].lstrip()) > 12):
    j += 1
body = ['  ' + l if l.strip() else l for l in lines[i0 + 1:j]]
lines[i0 + 1:j] = ['              try:'] + body + ['              except Exception as e_:   # this candidate cannot be prepared here: the tuner skips it',
                                                  '                  print(f"[tune] {name} {ch} skipped in preparation: {str(e_)[:80]}", flush=True)']
s = '\n'.join(lines)
rep("""        ts = _time(gs)
        top = sorted(range(len(ok)), key=lambda i: ts[i])[:3]""", """        if not ok:   # no candidate runs here: kernel_fn falls back to torch for this shape
            print(f"[tune] {layer} m={b}: no working candidate -> torch", flush=True)
            continue
        ts = _time(gs)
        top = sorted(range(len(ok)), key=lambda i: ts[i])[:3]""")
s = s.replace('Dense projections with losslessly compressed weights (v71)', 'Dense projections with losslessly compressed weights (v72)')
open(root + out, 'w').write(s)
print("v72: rx candidates")
