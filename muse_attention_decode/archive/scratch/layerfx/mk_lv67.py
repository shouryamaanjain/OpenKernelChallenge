# Adds lean8s VAR 67 (bulk page-table prefetch, bit 6) to the layer file's LV_SRC, behind MUSE_LV8_VAR (default 3).
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:80])
    s = s.replace(old, new)
rep('DEVI void lv_f16chunks(const uint4 x, uint4& c0, uint4& c1) {',
    'DEVI void l2_warm(const void* a, uint32_t bytes) {\n'
    'const uintptr_t lo = reinterpret_cast<uintptr_t>(a) & ~(uintptr_t)15, hi = (reinterpret_cast<uintptr_t>(a) + bytes + 15) & ~(uintptr_t)15;\n'
    'asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\\n" :: "l"(lo), "r"((uint32_t)(hi - lo)) : "memory");\n'
    '}\n'
    'DEVI void lv_f16chunks(const uint4 x, uint4& c0, uint4& c1) {')
old_pf = ('{\n'
          'const int nl = (p.max_pages * 4 + 127) >> 7, nq = 2 * p.Hkv * 16 * LV_NT;\n'
          'for (int k = ((yb % (2 * p.Hkv)) * 16 + rank) * LV_NT + tid; k < nl; k += nq)\n'
          'asm volatile("prefetch.global.L2 [%0];\\n" :: "l"(reinterpret_cast<const char*>(ptab) + (size_t)k * 128));\n'
          '}\n')
new_pf = ('if constexpr ((VAR & 64) != 0) {\n'
          'if (tid == 0) {\n'
          'const int ncta = 2 * p.Hkv * 16, ci = (yb % (2 * p.Hkv)) * 16 + rank;\n'
          'const int per = (p.max_pages + ncta - 1) / ncta, lo = min(p.max_pages, ci * per), hi = min(p.max_pages, lo + per);\n'
          'if (hi > lo) l2_warm(ptab + lo, (uint32_t)(hi - lo) * 4);\n'
          '}\n'
          '} else {\n'
          'const int nl = (p.max_pages * 4 + 127) >> 7, nq = 2 * p.Hkv * 16 * LV_NT;\n'
          'for (int k = ((yb % (2 * p.Hkv)) * 16 + rank) * LV_NT + tid; k < nl; k += nq)\n'
          'asm volatile("prefetch.global.L2 [%0];\\n" :: "l"(reinterpret_cast<const char*>(ptab) + (size_t)k * 128));\n'
          '}\n')
rep(old_pf, new_pf)
rep('auto kern = var == 3 ? lv::lean8s_kernel<3> :', 'auto kern = var == 67 ? lv::lean8s_kernel<67> : var == 3 ? lv::lean8s_kernel<3> :')
rep('load_inline("muse_layer_v338_lv",', 'load_inline("muse_layer_v338_lv_fxs",')
rep('_LV8 = int(os.environ.get("MUSE_LV8", "1"))\n', '_LV8 = int(os.environ.get("MUSE_LV8", "1"))\n_LV8_VAR = int(os.environ.get("MUSE_LV8_VAR", "3"))\n')
rep('cfg["sm_scale"] * cfg["qk_scale_factor"], 3)', 'cfg["sm_scale"] * cfg["qk_scale_factor"], _LV8_VAR)')
open(dst, "w").write(s)
print("ok", len(s))
