# exp57 = <src> + rts EARLY (OPT 1024): the consumer threads issue their cp.async copies of every stage at kernel entry
# (one commit group per stage) instead of after the barrier init + __syncthreads; the loop waits per stage with
# cp.async.wait_group + fence.proxy.async + a consumer named barrier (no data mbarriers). Why: rts (router m=16 / 32)
# put its first DRAM request ~0.3 us after CTA entry (same prologue as rtzy, clock64 stamps); mq EARLY won the o m=32
# H100 A/B. Twins: router m=32 ('rts', 32, 8, 0, 1152), m=16 ('rts', 16, 8, 0, 1152).
#   python3 scratch/runs34/mk_rtsearly.py <src.py> <dst.py> <module>
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
a = s.index("namespace rts {"); b = s.index("}  // namespace rts", a)
body = s[a:b]
def sub1(old, new):
    global body
    assert body.count(old) == 1, (body.count(old), old[:90]); body = body.replace(old, new)
# 1. the copy block -> lambda (arrive = mbarrier arrive per stage, else commit group per stage)
i0 = body.index("  // copies: thread li owns chunk column li & 7")
i1 = body.index("  if (tlc && tid == 0) tlc[1] = gtime();\n")
blk = body[i0:i1]
assert blk.count("      cp_arrive(s2u(&full[j]));\n") == 1
blk2 = blk.replace("      cp_arrive(s2u(&full[j]));\n", "      if (arrive) cp_arrive(s2u(&full[j])); else asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n")
lam = "  auto copies = [&](const bool arrive) {\n" + blk2 + "  };\n"
body = body[:i0] + "  if (!RE) copies(true);\n" + body[i1:]
# 2. define RE + the lambda before the barrier init; RE threads issue right away
sub1("  const int kb0 = ks * KBC;\n", "  const int kb0 = ks * KBC;\n  constexpr bool RE = OPT & 1024;   // mk_rtsearly.py\n" + lam + "  if (RE && tid < NCT) copies(false);\n")
# 3. per-stage wait
sub1("    mbar_wait(s2u(&full[j]), 0);\n",
     "    if constexpr (RE) {\n"
     "      switch (KBC - 1 - j) {\n"
     "        case 0: asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\"); break;\n"
     "        case 1: asm volatile(\"cp.async.wait_group 1;\" ::: \"memory\"); break;\n"
     "        case 2: asm volatile(\"cp.async.wait_group 2;\" ::: \"memory\"); break;\n"
     "        case 3: asm volatile(\"cp.async.wait_group 3;\" ::: \"memory\"); break;\n"
     "        case 4: asm volatile(\"cp.async.wait_group 4;\" ::: \"memory\"); break;\n"
     "        case 5: asm volatile(\"cp.async.wait_group 5;\" ::: \"memory\"); break;\n"
     "        case 6: asm volatile(\"cp.async.wait_group 6;\" ::: \"memory\"); break;\n"
     "        default: asm volatile(\"cp.async.wait_group 7;\" ::: \"memory\"); break;\n"
     "      }\n"
     "      asm volatile(\"fence.proxy.async.shared::cta;\" ::: \"memory\");\n"
     "      asm volatile(\"bar.sync 1, %0;\" :: \"n\"(NCT) : \"memory\");   // every consumer's stage-j copies landed\n"
     "    } else {\n"
     "      mbar_wait(s2u(&full[j]), 0);\n"
     "    }\n")
s = s[:a] + body + s[b:]
first = s.index("#define RTS_LIST ")
line_end = s.index("\n", first)
s = s[:line_end] + " RTSL(32, 8, 0, 1152) RTSL(16, 8, 0, 1152)" + s[line_end:]
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
for k, c in [(('router', 32), ('rts', 32, 8, 0, 1152)), (('router', 16), ('rts', 16, 8, 0, 1152))]:
    if c not in cd[k]: cd[k] = list(cd[k]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
i = s.index("\nTUNE_MARGIN = "); j = s.index("\n", i + 1)
s = s[:j] + "; exp57: + rts EARLY twins (mk_rtsearly.py)" + s[j:]
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'router 16:', cd[('router', 16)], '32:', cd[('router', 32)])
