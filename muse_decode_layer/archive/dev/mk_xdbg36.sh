#!/bin/bash
# xdbg36: final36 knobs (EFIN off so p.dbg reaches XMOE at v32). H200 in-layer XMOE start-up stamps (OKC_DEBUG: per-CTA globaltimer at entry (after the PDL wait), route done,
# gather done, WS_JOIN, phase A end, phase B end) on the final8 code (v356 + knobs); T >= 17 shapes only.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
K="_XMOE_MINT=17,_BND6=0,_WCMS=0,_LT_SEARCH=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_XRBN=2,_XMERGEF=1,_A_HSORT=1,_PSS16=2,_OGRID_FULL=1,_S1R=1,_XFINPP=1,_M8DRYR=0,_M8CXB=1,_M8CDRY=2,_M8FASTR=1,_XGATHC=1,_XEFIN=1,_XFIRST_C=1,_XFIRST_W=1,_UNP_RDMAX=8,_XRTC_ON=1,_MOEWAD=0,_XEFIN_MINT=9999"
python3 dev/set_knobs.py sub_v405u.py sub_xdbg0.py "$K" > /dev/null
python3 - <<'PY0'
s = open("sub_xdbg0.py").read()
old = "_XRTC = {}   # v424"
assert s.count(old) == 1
s = s.replace(old, "_XRTC = {0: ((88, 135, 140, 158, 173, 185, 200, 207), (92, 104, 115, 123, 132, 144, 156, 174))}   # v424")
open("sub_xdbg0.py", "w").write(s)
PY0
python3 dev/make_tlw.py sub_xdbg0.py sub_xdbg36.py
python3 - <<'PY'
s = open("sub_xdbg36.py").read()
def rp(old, new, cnt=1):
    global s
    n = s.count(old); assert n == cnt, (old[:80], n); s = s.replace(old, new)
rp("#define OKC_DEBUG 0", "#define OKC_DEBUG 1")
rp('st["xmoe"]["dbg0"] = torch.zeros(0, dtype=torch.int64, device=dev)', 'st["xmoe"]["dbg0"] = torch.zeros(132 * 8, dtype=torch.int64, device=dev)')
rp('    _sel = os.environ.get("TL_SHAPES")\n', '    _sel = os.environ.get("TL_SHAPES", "d32s,v16s,v32s,d32f,v32f")\n')
rp("""            # warm replays (no L2 flush in between; a tiny marker kernel separates them): cold - warm per kernel""",
"""            _xd = st.get("xmoe", {}).get("dbg0")
            if _xd is not None and _xd.numel():
                import statistics as _sx
                cols = {0: "entry", 1: "routed", 7: "gathered", 6: "joined", 2: "phA", 3: "phB"}
                acc = {k: ([], []) for k in cols}
                for _r in range(10):
                    flush.sum(); _xd.zero_(); g.replay(); torch.cuda.synchronize()
                    d = _xd.view(-1, 8).double().cpu()
                    ok = d[:, 0] > 0
                    if not bool(ok.any()):
                        continue
                    t0 = float(d[ok, 0].min())
                    for k in cols:
                        v = (d[ok, k] - t0) / 1000.0
                        v = v[d[ok, k] > 0]
                        if v.numel():
                            acc[k][0].append(float(v.median())); acc[k][1].append(float(v.max()))
                print(f"XDBG {lname:3s} {layer:7s} " + " | ".join(
                    f"{cols[k]} {_sx.median(acc[k][0]):.1f}/{_sx.median(acc[k][1]):.1f}" for k in cols if acc[k][0]), flush=True)
            # warm replays (no L2 flush in between; a tiny marker kernel separates them): cold - warm per kernel""")
open("sub_xdbg36.py", "w").write(s)
compile(s, "sub_xdbg36.py", "exec")
n = len(s.encode())
print("sub_xdbg36.py", n)
assert n < 1_000_000
PY
