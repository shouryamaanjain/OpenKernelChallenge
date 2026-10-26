# Per-phase clock profile of the attn8q consumer loop. usage: mk_pp8q.py SRC DST MODNAME
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
s = s.replace("struct Params {", "struct Params {\n  long long* ph;", 1)
s = s.replace("DEVI uint32_t smem_u32(", 'DEVI uint32_t CK() { uint32_t r; asm volatile("mov.u32 %0, %%clock;" : "=r"(r) :: "memory"); return r; }\nDEVI uint32_t smem_u32(', 1)
s = s.replace("int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale) {",
              "int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale, torch::Tensor ph) {", 1)
s = s.replace("  Params p;\n", "  Params p;\n  p.ph = reinterpret_cast<long long*>(ph.data_ptr());\n", 1)
s = s.replace("int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale);",
              "int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale, torch::Tensor ph);", 1)
s = s.replace("\n_mod = None\n", "\n_mod = None\nPH = torch.zeros(4096 * 64, dtype=torch.int64, device='cuda')\n", 1)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])\n    return out', 'cfg["sm_scale"] * cfg["qk_scale_factor"], PH)\n    return out', 1)
k0 = s.index("attn8q_kernel(Params p, int chunk)")
def ins(anchor, text, after=True, start=None):
    global s
    i = s.find(anchor, start if start is not None else k0)
    assert i >= 0, anchor
    j = i + len(anchor) if after else i
    s = s[:j] + text + s[j:]
    return j
j = ins("    issue_qk(par);\n    wg_commit();\n    wg_wait0();\n", "    uint32_t tA = 0, tB = 0, tC = 0, tD = 0, tE = 0, tF = 0, tG = 0; int nit = 0;\n")
j = ins("    for (int it = par; it < ntiles; it += 2) {\n", "      uint32_t c0 = CK();\n", start=j)
j = ins("                       :: \"r\"(vtw + sto[ui]), \"r\"(e0), \"r\"(o0), \"r\"(e1), \"r\"(o1) : \"memory\");\n        }\n      }\n", "      uint32_t c1 = CK(); tA += c1 - c0;\n", start=j)
j = ins("      float alpha[2];\n      softmax_h(sh, R, cs8, a8, pr, alpha);\n", "      uint32_t c2 = CK(); tB += c2 - c1;\n", start=j)
j = ins("      fence_async_smem();          // this warpgroup's V^T stores", "      uint32_t c3 = CK(); tC += c3 - c2;\n", after=False, start=j)
j = ins("      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's V reads done\n", "      uint32_t c4 = CK(); tD += c4 - c3;\n", start=j)
j = ins("      wgmma_n72(o, pr[1], dvt + 2);\n", "      uint32_t c5 = CK(); tE += c5 - c4;\n", start=j)
j = ins("      issue_qk(it + 2);\n", "      uint32_t c6 = CK(); tF += c6 - c5;\n", start=j)
j = ins("      wg_commit();\n      wg_wait0();\n", "      uint32_t c7 = CK(); tG += c7 - c6; nit++;\n", start=j)
j = ins("    // ---- 4c. push partial rows: row (token 2*cwp + hf", "    if (lane == 0) { long long* q = p.ph + (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * 64 + (w * 4 + cwp) * 8 / 2;\n"
        "      if (cwp < 2) { long long* r = p.ph + (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * 64 + (w * 2 + cwp) * 8; r[0] = tA; r[1] = tB; r[2] = tC; r[3] = tD; r[4] = tE; r[5] = tF; r[6] = tG; r[7] = nit; } (void)q; }\n",
        after=False, start=j)
# gatherer loop phases (thread 512 writes slots 48..52 of its CTA row)
jg = s.index("    for (int tl = QPD; tl < ntiles; tl++) {", k0)
s = s[:jg] + "    uint32_t gE = 0, gI = 0, gG = 0, gX = 0; int gn = 0;\n" + s[jg:]
jg = ins("    for (int tl = QPD; tl < ntiles; tl++) {\n", "      uint32_t g0 = CK();\n", start=jg)
jg = ins("      if (tl >= QS) mbar_wait_cta(empty0 + 8 * ((tl - QS) % QS), ((tl - QS) / QS) & 1);   // its slot is free\n", "      uint32_t g1 = CK(); gE += g1 - g0;\n", start=jg)
jg = ins("      mbar_wait_cta(idxb0 + 8 * (tl % (2 * QS)), (tl / (2 * QS)) & 1);                // its page-table entries\n", "      uint32_t g2 = CK(); gI += g2 - g1;\n", start=jg)
jg = ins("      else { cp_wait<0>(); mbar_arrive(full0 + 8 * (tl % QS)); }   // plain stores in the slot: release synchronously\n", "      uint32_t g3 = CK(); gG += g3 - g2;\n", start=jg)
jg = ins("        cp_async_arrive(idxb0 + 8 * ((tl + QIDX - QPD) % (2 * QS)));\n      }\n", "      uint32_t g4 = CK(); gX += g4 - g3; gn++;\n", start=jg)
jg = ins("    cp_wait<0>();\n    named_bar(14, NTQ);", "    if (tid == 512) { long long* r = p.ph + (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * 64 + 48; r[0] = gE; r[1] = gI; r[2] = gG; r[3] = gX; r[4] = gn; }\n", after=False, start=jg)
open(dst, "w").write(s)
print("wrote", dst)
