"""v477 PPF (pooler L2 prefetch-ahead): wgemmc's producer issues cp.async.bulk.prefetch.L2 for the weight unit PPF units
ahead of the one it loads into the ring (and, right before the post-wait loop, for the first PPF units beyond the ring).
L2 prefetches return nothing to the SM, so they add DRAM-side depth without smem or SM response-FIFO slots (the H200
pooler is ring-depth starved: ab283 P6 / Q6 -3..-4%). prew bits 24-27 = distance (0 off); knob _PPF (T <= 32 pooler).
Apply on top of v476. usage: python dev/build_v477.py in.py out.py"""
import sys
src_f, out_f = sys.argv[1:3]
s = open(src_f).read()
a = s.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
b = s.index("static void wgemmc_launch(", a)
body = s[a:b]
old_loop = ("for (int i = npre; i < nu; i++) {\nconst int slot = i % S;\nmbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);\n"
            "const int u = unit(i), kc = u % KC;\nconst uint32_t fb = smem_u32(&full[slot]);\nmbar_expect_tx(fb, CT_BYTES + TN * 128);\n"
            "bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * CT_GSTRIDE, CT_BYTES, fb);\n"
            "tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, 0, fb);\n}")
assert body.count(old_loop) == 1, body.count(old_loop)
new_loop = ("const int pfd = (prew >> 24) & 15;   // v477 PPF: L2 prefetch distance in units (0 = off)\n"
            "for (int i = npre; i < (nu < npre + pfd ? nu : npre + pfd); i++)\n"
            "asm volatile(\"cp.async.bulk.prefetch.L2.global [%0], %1;\" :: \"l\"(wpk + (size_t)unit(i) * CT_GSTRIDE), \"r\"((uint32_t)CT_BYTES) : \"memory\");\n"
            + old_loop[:-1] +
            "if (pfd && i + pfd < nu) asm volatile(\"cp.async.bulk.prefetch.L2.global [%0], %1;\" :: \"l\"(wpk + (size_t)unit(i + pfd) * CT_GSTRIDE), \"r\"((uint32_t)CT_BYTES) : \"memory\");\n}")
body = body.replace(old_loop, new_loop)
s = s[:a] + body + s[b:]
old_py = "| (((_PDEEP8 if T <= 8 else _PDEEP16 if T <= 16 else 0) & 1) << 18)"
assert s.count(old_py) == 1
s = s.replace(old_py, old_py + " | ((_PPF & 15) << 24)")
j = s.index("\n_PDEEP16 = int(")
j = s.index("\n", j + 1)
s = s[:j + 1] + '_PPF = int(os.environ.get("MUSE_PPF", "0"))   # v477: pooler L2 prefetch-ahead distance (units, 0 = off)\n' + s[j + 1:]
open(out_f, "w").write(s)
print(out_f, len(s.encode()))
