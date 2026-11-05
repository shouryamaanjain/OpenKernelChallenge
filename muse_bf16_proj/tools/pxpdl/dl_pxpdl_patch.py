# PDL for the layer's ported bf16_proj kernels dg / og / wqx (+ bit 2: og o-proj at T = 256), from muse_bf16_proj (Nov 4):
#   python3 dl_pxpdl_patch.py <in.py> <out.py> [--rename]   (reads <in.py> read-only; --rename = new module names, local
#   tests only, so the layer's cached v329_px / v388_uk builds are not clobbered)
# Knob MUSE_PXPDL (default 0 = behaviour as before):
#   bit 1 (runtime: px_set_pdl() in the PX and UK modules, set from _PXPDL before each launch; the kernels get it as an
#          argument, so 0 = final52 exactly): dg_run / og_run / wqx_run launch with cudaLaunchAttributeProgrammaticStreamSerialization. In the kernels
#          (unconditional, a no-op without a PDL launch): griddepcontrol.wait right before the first x load (dg: thread
#          0 before its prologue issue; og: the producer issues its prologue W stages first, waits, then the x stages;
#          wqx: the x producer(s) before the x ring fill; W rings, records, barrier init and tensormap prefetch stay
#          before the wait) and griddepcontrol.launch_dependents at the consumers' loop end (dg: all threads before
#          the epilogue). Outputs are written only after the loops, so nothing a predecessor reads is written early.
import sys

SRC, DST = sys.argv[1], sys.argv[2]
s = open(SRC).read()
n0 = len(s.encode())


def sub1(old, new, within=None):
    global s
    if within is None:
        c = s.count(old)
        assert c == 1, (c, old[:100])
        s = s.replace(old, new)
        return
    a = s.index(within[0]); b = s.index(within[1], a)
    seg = s[a:b]
    c = seg.count(old)
    assert c == 1, (c, old[:100], within[0][:40])
    s = s[:a] + seg.replace(old, new) + s[b:]


W = 'if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");\n'
T = 'if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n'
PXH = ('static int g_px_pdl = 0; void px_set_pdl(int64_t v) { g_px_pdl = (int)v; }\n'
       'static int px_pdl_(cudaLaunchAttribute* a) { if (g_px_pdl & 1) { a->id = cudaLaunchAttributeProgrammaticStreamSerialization; '
       'a->val.programmaticStreamSerializationAllowed = 1; return 1; } return 0; }\n')
DG = ('namespace dg {', 'void dg_run(')
OG = ('namespace og {', 'void og_run(')
# dg: wait before the prologue issue (thread 0 issues x and W of a stage together), trigger before the epilogue
sub1('asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\nfor (int s = 0; s < STG && s < KS; s++) issue(s);',
     'asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n' + W + 'for (int s = 0; s < STG && s < KS; s++) issue(s);', DG)
sub1('constexpr int FR = NCH * 32 * 16;', T + 'constexpr int FR = NCH * 32 * 16;', DG)
# og: prologue W stages, wait, then the prologue x stages; trigger at the consumers' loop end
sub1('} else tma_2d_h(dst, &wmap, s * 64, lr0, bar, pol);\nif (CL == 1) tma_2d(dst + GG::WT, &xmap, s * 64, t0, bar);\n}\n}\nif (CL > 1) {',
     '} else tma_2d_h(dst, &wmap, s * 64, lr0, bar, pol);\nif (CL == 1 && !pdl) tma_2d(dst + GG::WT, &xmap, s * 64, t0, bar);\n}\n'
     + 'if (pdl) { asm volatile("griddepcontrol.wait;" ::: "memory"); if (CL == 1) for (int s = 0; s < STG; s++) tma_2d(sb + s * GG::STAGE + GG::WT, &xmap, s * 64, t0, s2u(&full[s])); }\n}\nif (CL > 1) {', OG)
sub1('wg_wait<0>();\n#pragma unroll\nfor (int i = 0; i < TN / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");',
     'wg_wait<0>();\n' + T + '#pragma unroll\nfor (int i = 0; i < TN / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");', OG)
# launchers in PX_SRC
sub1('void dg_run(torch::Tensor w,', PXH + 'void dg_run(torch::Tensor w,', ('PX_SRC = r"""', 'PX_CPP = """'))
for nm, rng in (('dg', ('void dg_run(', 'void og_run(')), ('og', ('void og_run(', 'PX_CPP = """'))):
    sub1('cudaLaunchAttribute at[1];', 'cudaLaunchAttribute at[2];', rng)
    sub1('lc.attrs = at; lc.numAttrs = 1;', 'lc.attrs = at; lc.numAttrs = 1 + px_pdl_(at + 1);', rng)
# wqx (UK_SRC): waits in the x producer(s), trigger at the consumers' loop end, PDL launch
WQ = ('namespace wqx {', 'void wqx_run(')
sub1('if (!NOW) for (int c = 0; c < XS && c < NCH; c++) xload(c);', W + 'if (!NOW) for (int c = 0; c < XS && c < NCH; c++) xload(c);', WQ)
sub1('} else if (XM && lane == 0 && xi >= 0 && xi < 3 && !(ABL & 2)) {\n',
     '} else if (XM && lane == 0 && xi >= 0 && xi < 3 && !(ABL & 2)) {\n' + W, WQ)
sub1('wg_wait<0>();\n#pragma unroll\nfor (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");',
     'wg_wait<0>();\n' + T + '#pragma unroll\nfor (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");', WQ)
UKR = ('void wqx_run(torch::Tensor w,', 'TORCH_CHECK(false, "wqx: no instantiation')
sub1('void wqx_run(torch::Tensor w,', PXH + 'void wqx_run(torch::Tensor w,', ('UK_SRC = r"""', 'UK_CPP = """'))
sub1('cudaLaunchAttribute at[1];', 'cudaLaunchAttribute at[2];', UKR)
sub1('cfg.attrs = at; cfg.numAttrs = s > 1 ? 1 : 0;', 'cfg.attrs = at; cfg.numAttrs = s > 1 ? 1 : 0; cfg.numAttrs += px_pdl_(at + cfg.numAttrs);', UKR)
# Python: knob + og at T = 256
sub1('_PX = int(os.environ.get("MUSE_PX", "3"))',
     '_PX = int(os.environ.get("MUSE_PX", "3"))\n_PXPDL = int(os.environ.get("MUSE_PXPDL", "0"))   # bf16_proj dl_pxpdl_patch: 1 = PDL for dg / og / wqx, 2 = og o-proj at T=256')
# the runtime flag reaches the kernels as an argument (pdl), so _PXPDL = 0 is final52's behaviour exactly
sub1('int m, int N, int KS, long long* dbg, int ntiles, int pk) {', 'int m, int N, int KS, long long* dbg, int ntiles, int pk, int pdl) {', DG)
sub1('m, N, KS, dbgp, ntiles, pk);', 'm, N, KS, dbgp, ntiles, pk, g_px_pdl & 1);', ('void dg_run(', 'void og_run('))
sub1('const __nv_bfloat16* __restrict__ wpk, long long* __restrict__ dbg, int xbytes) {', 'const __nv_bfloat16* __restrict__ wpk, long long* __restrict__ dbg, int xbytes, int pdl) {', OG)
sub1('dp, xrows * 128);', 'dp, xrows * 128, g_px_pdl & 1);', ('void og_run(', 'PX_CPP = """'))
sub1('unsigned* tick;\nunsigned* flg;\n};', 'unsigned* tick;\nunsigned* flg;\nint pdl;\n};', WQ)
sub1('const bool wprod = warp == NCW && lane == 0, xprod = warp == NCW + 1 && lane == 0;', 'const bool wprod = warp == NCW && lane == 0, xprod = warp == NCW + 1 && lane == 0;\nconst int pdl = p.pdl;', WQ)
sub1('p.out = (__nv_bfloat16*)out.data_ptr();', 'p.out = (__nv_bfloat16*)out.data_ptr(); p.pdl = g_px_pdl & 1;', UKR)
# exports + setter calls right before the launches (the H200 A/B toggles _PXPDL inside one process)
sub1('void og_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, int64_t WP, torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL);\n"""',
     'void og_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, int64_t WP, torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL);\nvoid px_set_pdl(int64_t v);\n"""')
sub1('functions=["dg_run", "og_run"]', 'functions=["dg_run", "og_run", "px_set_pdl"]')
sub1('void uk_set_carve(int64_t c);\n"""', 'void uk_set_carve(int64_t c);\nvoid px_set_pdl(int64_t v);\n"""')
sub1('functions=["rd_run", "wq_run", "wqx_run", "uk_set_carve"]', 'functions=["rd_run", "wq_run", "wqx_run", "uk_set_carve", "px_set_pdl"]')
sub1('            _px_mod().dg_run(st["qkv"], data["attn_input"], qkv_bf, 128, 80, 4, 107, st["nodbg"])',
     '            _px_mod().px_set_pdl(_PXPDL & 1)\n            _px_mod().dg_run(st["qkv"], data["attn_input"], qkv_bf, 128, 80, 4, 107, st["nodbg"])')
sub1('        _px_mod().og_run(st["o_ogpk"], og, a, 128, 1, 1, 8, 1, st["nodbg"], 0, 1, 1)',
     '        _px_mod().px_set_pdl(_PXPDL & 1)\n        _px_mod().og_run(st["o_ogpk"], og, a, 128, 1, 1, 8, 1, st["nodbg"], 0, 1, 1)')
WQC = '_uk_mod().wqx_run(ust, moe, f, esc, st["uk_KB"], st["uk_base"], 4, 3, 2, st["uk_dbg"], 134610944, kbs, *st["uk_wqx_dum"])'
assert s.count(WQC) == 2, s.count(WQC)
s = s.replace(WQC, '_uk_mod().px_set_pdl(_PXPDL & 1); ' + WQC)
# og at T = 256 (bit 2, default off): wgmma_ss<256> (generated in the exact style of the layer's <128> one), one OG_LIST
# instance, the o-proj dispatch at T = 256 (only when _PX & 2 and _LT_ODT["o"] is BF16, as at T = 128)
def _wg(N):
    nr = N // 2
    return (f'template <> DEV void wgmma_ss<{N}>(float* d, uint64_t da, uint64_t db, int acc) {{\n'
            f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nr + 2}, 0;\\n"\n'
            f'"wgmma.mma_async.sync.aligned.m64n{N}k16.f32.bf16.bf16 {{' + ", ".join(f"%{k}" for k in range(nr)) + f'}}, %{nr}, %{nr + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
            f': ' + ", ".join(f'"+f"(d[{k}])' for k in range(nr)) + '\n: "l"(da), "l"(db), "r"(acc));\n}\n')
_a = s.index('template <> DEV void wgmma_ss<128>', s.index('namespace og {')); _b = s.index('\n}\n', _a) + 3
assert s[_a:_b] == _wg(128), 'og wgmma_ss<128> differs from the generator'
s = s[:_b] + _wg(256) + s[_b:]
sub1('#define OG_LIST OGL(128, 1, 1, 8, 1, 0, 1, 1)', '#define OG_LIST OGL(128, 1, 1, 8, 1, 0, 1, 1) OGL(256, 1, 1, 5, 1, 0, 1, 1)')
sub1('elif T == 128 and (_PX & 2) and _LT_ODT["o"] == torch.bfloat16:',
     'elif (T == 128 or (T == 256 and _PXPDL & 2)) and (_PX & 2) and _LT_ODT["o"] == torch.bfloat16:')
sub1('_px_mod().og_run(st["o_ogpk"], og, a, 128, 1, 1, 8, 1, st["nodbg"], 0, 1, 1)',
     '_px_mod().og_run(st["o_ogpk"], og, a, T, 1, 1, 8 if T == 128 else 5, 1, st["nodbg"], 0, 1, 1)')
if "--rename" in sys.argv:
    for a, b in (('"muse_layer_v329_px"', '"muse_layer_pxpdl_px"'), ('"muse_layer_v388_uk"', '"muse_layer_pxpdl_uk"')):
        assert s.count(a) == 1, a
        s = s.replace(a, b)
open(DST, "w").write(s)
compile(s, DST, "exec")
print(f"{SRC} -> {DST}: {n0} -> {len(s.encode())} bytes (+{len(s.encode()) - n0})")
