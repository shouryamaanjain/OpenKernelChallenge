"""v204 = base + the T >= 16 MoE rebased from muse_moe_w4a16 v118 onto v128 (dev/rebase_moe2.py: build_v173b's
adapter, which accepts v128's IDS8 id array and EDISP dispatch copy), with:
  - v118's W-unit costs kept (WC16/32/48/64 = 156/172/195/218: ab44 found v126's retune null in-layer)
  - v128's phase-1 pool change (their lab70 dq11a: DQ1_PER_CTA = 1 + DQ1A, -0.68% standalone, d16n -2.2%) made a run-time
    mode instead of compile flags: rr bits 18-19 = mode (0: off = v118's pool, 1: DQ1 in every phase 1, 2: DQ1A = only
    in a phase 1 without W units), bits 20-23 = DQ1_PER_CTA; knobs _MOEDQ1 (env MUSE_MOEDQ1, default 2), _MOEDQ1PC (1)
python build_v204.py base out tag [new_sibling]"""
import re, subprocess, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC, OUT, TAG = sys.argv[1:4]
NEW = sys.argv[4] if len(sys.argv) > 4 else "/home/ubuntu/okc-work/muse_moe_w4a16/sub_v128.py"
subprocess.run([sys.executable, D + "dev/rebase_moe2.py", "/home/ubuntu/okc-work/muse_moe_w4a16/sub_v118.py", NEW, SRC, OUT, TAG],
               check=True, stdout=subprocess.DEVNULL)
s = open(OUT).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


rep("""#define WC16 152
#define WC32 182
#define WC48 208
#define WC64 244""", """#define WC16 156
#define WC32 172
#define WC48 195
#define WC64 218""")
rep("  int dqpc;                  // layer: DQ_PER_CTA at run time\n",
    "  int dqpc;                  // layer: DQ_PER_CTA at run time\n"
    "  int dq1, dq1pc;            // layer: phase-1 pool mode (0 off, 1 DQ1, 2 DQ1A) and its units per CTA (moe v128)\n")
rep("  p.depth3 = (int)((rr >> 17) & 1);\n",
    "  p.depth3 = (int)((rr >> 17) & 1);\n  p.dq1 = (int)((rr >> 18) & 3);\n  p.dq1pc = (int)((rr >> 20) & 15);\n")
rep("""#elif defined(DQ1_PER_CTA)
#ifdef DQ1A
    // phase 1 without W units: DQ1_PER_CTA (its pool units are mostly expert switches, ~1 us of W2-row B each); phase 1
    // with W units keeps the default pool (it absorbs the W cost model's imbalance)
    const int D = nW >= G ? 0 : min(nAll / 4, (ph == 0 || nW > 0 ? DQ_PER_CTA : DQ1_PER_CTA) * G);
#else
    const int D = nW >= G ? 0 : min(nAll / 4, (ph == 0 ? DQ_PER_CTA : DQ1_PER_CTA) * G);
#endif
#else""", """#else
    // layer: the moe v128 phase-1 pool at run time: DQ1 = p.dq1pc units per CTA in phase 1 (its pool units are mostly
    // expert switches, ~1 us of W2-row B each); DQ1A only in a phase 1 without W units (with W units the default pool
    // absorbs the W cost model's imbalance)
    const bool dq1_ = p.dq1 == 1 ? ph == 1 : (p.dq1 == 2 ? (ph == 1 && nW == 0) : false);
    const int D = nW >= G ? 0 : min(nAll / 4, (dq1_ ? p.dq1pc : DQ_PER_CTA) * G);
#endif
#if 0""")
call = "_MOERR | ((1 << 17) if T <= _MOED3 else 0),"
n = s.count(call)
assert n == 3, n
s = s.replace(call, "_MOERR | ((1 << 17) if T <= _MOED3 else 0) | (_MOEDQ1 << 18) | (_MOEDQ1PC << 20),")
rep("""_RTAB = [0]
""", """_RTAB = [0]
_MOEDQ1 = int(os.environ.get("MUSE_MOEDQ1", "2"))   # moe v128 phase-1 pool: 0 off (v118), 1 DQ1, 2 DQ1A (rr bits 18-19)
_MOEDQ1PC = 1   # its units per CTA (rr bits 20-23)
""")
s = re.sub(r'"muse_layer_v\d+[a-z]*(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
