# add_dgrs.py: give a generated submission's dg kernel an RS mode (x fragments by ldmatrix.x4 from the 128B-swizzled
# x tile, wgmma A from registers; only W goes through the ~64 B/clk wgmma operand path) and add RS candidates.
# RS is selected by STG + 1000 in the ("dg", MT, NC, CL, STG) tuple (dispatch signature unchanged).
# usage: python add_dgrs.py <in.py> <out.py> "<layer>:<bucket>:<MT>:<NC>:<CL>:<STG code incl. +100 push, +1000 RS>" ...
import sys, re, ast

def main():
    inp, outp = sys.argv[1], sys.argv[2]
    specs = [a.split(":") for a in sys.argv[3:]]
    s = open(inp).read()
    def rep(old, new, cnt=1):
        nonlocal s
        assert s.count(old) == cnt, (old[:80], s.count(old))
        s = s.replace(old, new)
    i0 = s.index("namespace dg {")
    i1 = s.index("}  // namespace dg", i0)
    body = s[i0:i1]
    Ns = [64, 72, 80, 96, 128, 136, 144]
    w = ["DEV void ldsm_x4(uint32_t* r, uint32_t addr) {\n"
         "  asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\" : \"=r\"(r[0]), \"=r\"(r[1]), \"=r\"(r[2]), \"=r\"(r[3]) : \"r\"(addr));\n}\n",
         "template <int N> DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int acc);\n"]
    for N in Ns:
        nr = N // 2
        regs = ", ".join(f"%{i}" for i in range(nr))
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
        w.append(f"template <> DEV void wgmma_rs<{N}>(float* d, const uint32_t* a, uint64_t db, int acc) {{\n"
                 f"  asm volatile(\"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nr + 5}, 0;\\n\"\n"
                 f"      \"wgmma.mma_async.sync.aligned.m64n{N}k16.f32.bf16.bf16 {{{regs}}}, {{%{nr}, %{nr + 1}, %{nr + 2}, %{nr + 3}}}, %{nr + 4}, p, 1, 1, 0;\\n}}\\n\"\n"
                 f"      : {cons}\n"
                 f"      : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"l\"(db), \"r\"(acc));\n}}\n")
    old_ns = "DEV void named_sync(int id, int n)"
    assert body.count(old_ns) == 1
    body = body.replace(old_ns, "".join(w) + old_ns)
    o1 = "template <int MT, int NC, int CL, int STG, bool PUSH = false>\n__global__"
    assert body.count(o1) == 1
    body = body.replace(o1, "template <int MT, int NC, int CL, int STG, bool PUSH = false, int RS = 0>\n__global__")
    o2 = """      wg_fence();
#pragma unroll
      for (int k = 0; k < 4; k++) wgmma_ss<NC>(acc, make_desc(xa + k * 32), make_desc(wa + k * 32), (s | k) != 0);
      wg_commit();"""
    assert body.count(o2) == 1
    body = body.replace(o2, """      if constexpr (RS) {
        // RS: A = this warp's 16 tokens x 16 k of the 128B-swizzled x tile (row r: 16 B chunk c at ((c ^ (r & 7)) << 4))
        const int lw = (tid & 127) >> 5, ll = tid & 31;
        const int row = lw * 16 + (ll & 7) + ((ll >> 3) & 1) * 8;
        uint32_t af[4][4];
#pragma unroll
        for (int k = 0; k < 4; k++) ldsm_x4(af[k], xa + row * 128 + ((((2 * k) + (ll >> 4)) ^ (row & 7)) << 4));
        wg_fence();
#pragma unroll
        for (int k = 0; k < 4; k++) wgmma_rs<NC>(acc, af[k], make_desc(wa + k * 32), (s | k) != 0);
      } else {
        wg_fence();
#pragma unroll
        for (int k = 0; k < 4; k++) wgmma_ss<NC>(acc, make_desc(xa + k * 32), make_desc(wa + k * 32), (s | k) != 0);
      }
      wg_commit();""")
    s = s[:i0] + body + s[i1:]
    # launcher: STG >= 1000 -> RS; macros get the RS flag
    rep("#define DGL(mt, nc, cl, stg) DGX(mt, nc, cl, stg, false, stg)\n#define DGP(mt, nc, cl, stg) DGX(mt, nc, cl, stg, true, (stg + 100))\n#define DGX(mt, nc, cl, stg, push, code)",
        "#define DGL(mt, nc, cl, stg) DGX(mt, nc, cl, stg, false, stg, 0)\n#define DGP(mt, nc, cl, stg) DGX(mt, nc, cl, stg, true, (stg + 100), 0)\n"
        "#define DGPR(mt, nc, cl, stg) DGX(mt, nc, cl, stg, true, (stg + 1100), 1)\n#define DGLR(mt, nc, cl, stg) DGX(mt, nc, cl, stg, false, (stg + 1000), 1)\n"
        "#define DGX(mt, nc, cl, stg, push, code, rs)")
    rep("    auto kf = dg::kern<mt, nc, cl, stg, push>;", "    auto kf = dg::kern<mt, nc, cl, stg, push, rs>;")
    inst = []
    for sp in specs:
        mt, nc, cl, code = int(sp[2]), int(sp[3]), int(sp[4]), int(sp[5])
        assert code >= 1000
        c = code - 1000
        inst.append(f"DGPR({mt}, {nc}, {cl}, {c - 100})" if c >= 100 else f"DGLR({mt}, {nc}, {cl}, {c})")
    rep('  TORCH_CHECK(false, "dg: no instantiation for MT=",', "  " + " ".join(sorted(set(inst))) + '\n  TORCH_CHECK(false, "dg: no instantiation for MT=",')
    # candidates
    k = s.index("\nCANDS = {"); e = s.index("\n}\n", k)
    cands = ast.literal_eval(s[k + len("\nCANDS = "):e + 2])
    for sp in specs:
        key = (sp[0], int(sp[1]))
        ch = ("dg", int(sp[2]), int(sp[3]), int(sp[4]), int(sp[5]))
        if ch not in cands.setdefault(key, []):
            cands[key].append(ch)
    lines = ["CANDS = {"] + [f"    {kk!r}: {v!r}," for kk, v in sorted(cands.items())] + ["}"]
    s = s[:k + 1] + "\n".join(lines) + s[e + 2:]
    s = re.sub(r'load_inline\("muse_proj_v(\w+)"', r'load_inline("muse_proj_v\1rs"', s, count=1)
    open(outp, "w").write(s)
    print("wrote", outp, inst)

if __name__ == "__main__":
    main()
