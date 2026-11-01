# p460: attn8g4_kernel = attn8g3 with FOUR consumer warpgroups (640 threads; setmaxnreg: gatherer 64, consumers 104), for the
# V1F (verify1 full) and FX (verify16/32 sliding) instances; warpgroup w takes tiles w, w + 4, ...; four-way in-CTA merge.
# Runtime bit 40 (python G3_W4). attn8g3 itself is unchanged.
# usage: p460.py SRC DST MODNAME
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
a = s.index("template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false, bool PG = false, bool E2G = false>")
b = s.index("// ================================================================ lean verify1 sliding")
k = s[a:b]
def kr(old, new, cnt=1):
    global k
    assert k.count(old) == cnt, (k.count(old), old[:90])
    k = k.replace(old, new)
kr("template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false, bool PG = false, bool E2G = false>",
   "template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false>   // attn8g3 with four consumer warpgroups")
kr("__global__ void __launch_bounds__(512, 1) attn8g3_kernel(Params p, int chunk) {",
   "__global__ void __maxnreg__(96) attn8g4_kernel(Params p, int chunk) {\n  constexpr bool PG = false, E2G = false;")
kr("uint8_t* vtp = ring + GS3 * G3SLOT;                                    // [3][72][64] e4m3 V^T + ones rows, per consumer",
   "uint8_t* vtp = ring + GS3 * G3SLOT;                                    // [4][72][64] e4m3 V^T + ones rows, per consumer")
kr("int* idxr = reinterpret_cast<int*>(vtp + 3 * H_VT);", "int* idxr = reinterpret_cast<int*>(vtp + 4 * H_VT);")
kr("const bool is_gather = warp_id >= 12;   // warpgroup 3", "const bool is_gather = warp_id >= 16;   // warpgroup 4")
kr("    if (tid == 384) {\n      mbar_init(smem_u32(&ent_bar), 1);", "    if (tid == 512) {\n      mbar_init(smem_u32(&ent_bar), 1);")
kr("  if (tid == 384) {\n    for (int i = 0; i < GS3; i++) {", "  if (tid == 512) {\n    for (int i = 0; i < GS3; i++) {")
kr("  if (tid < 384) {   // the consumers load the prologue rows", "  if (tid < 512) {   // the consumers load the prologue rows")
kr("    for (int k = u; k < NQ * 8; k += 384)", "    for (int k = u; k < NQ * 8; k += 512)")
kr("    for (int k = u; k < nmine * 8; k += 384) {", "    for (int k = u; k < nmine * 8; k += 512) {")
kr("    for (int k = q * 512 + tid; k < nl; k += nparts * 512)", "    for (int k = q * 640 + tid; k < nl; k += nparts * 640)")
# gatherer: shrink before its first copy (both prologue branches)
kr("  if (V1F && is_gather) {\n    if (wtid < env - ekb)", "  if (is_gather) asm volatile(\"setmaxnreg.dec.sync.aligned.u32 64;\\n\" ::: \"memory\");   // 128 x 64 + 512 x 104 = the pool\n  if (V1F && is_gather) {\n    if (wtid < env - ekb)")
kr("    named_bar(5, 384);   // the consumers' prologue rows landed", "    named_bar(5, 512);   // the consumers' prologue rows landed")
kr("    for (int k = tid; k < nmine * 32; k += 384) {   // gates -> sigmoid (f16), off the tail", "    for (int k = tid; k < nmine * 32; k += 512) {   // gates -> sigmoid (f16), off the tail")
kr("      for (int k = tid; k < L * 32; k += 384) {", "      for (int k = tid; k < L * 32; k += 512) {")
kr("      named_bar(5, 384);\n    }", "      named_bar(5, 512);\n    }")
kr("  named_bar(1, 512);   // the q staging (in the V^T buffers) is consumed\n  for (int k = tid; k < 3 * 32; k += 512)",
   "  named_bar(1, 640);   // the q staging (in the V^T buffers) is consumed\n  for (int k = tid; k < 4 * 32; k += 640)")
# gatherer end: re-grow after every consumer grew
kr("      if (!V1F && tl + GIX - G3PD < ntiles) {\n        issue_idx(tl + GIX - G3PD);\n        cp_commit();\n        cp_async_arrive(idxb0 + 8 * ((tl + GIX - G3PD) % (2 * GS3)));\n      }\n    }\n    cp_wait<0>();\n  } else {",
   "      if (!V1F && tl + GIX - G3PD < ntiles) {\n        issue_idx(tl + GIX - G3PD);\n        cp_commit();\n        cp_async_arrive(idxb0 + 8 * ((tl + GIX - G3PD) % (2 * GS3)));\n      }\n    }\n    cp_wait<0>();\n    named_bar(14, 640);   // re-grow only after every consumer grew its registers (else a deadlock)\n    asm volatile(\"setmaxnreg.inc.sync.aligned.u32 96;\\n\" ::: \"memory\");\n  } else {\n    asm volatile(\"setmaxnreg.inc.sync.aligned.u32 104;\\n\" ::: \"memory\");\n    named_arrive(14, 640);")
kr("    // ---- 3c. consumers: warpgroup w takes tiles w, w + 3, ...", "    // ---- 3c. consumers: warpgroup w takes tiles w, w + 4, ...")
kr("    for (int it = w; it < ntiles; it += 3) {", "    for (int it = w; it < ntiles; it += 4) {")
kr("      issue_qk(it + 3);", "      issue_qk(it + 4);")
# four-way in-CTA merge
kr("    named_bar(7, 384);   // every tile consumed: the ring is free", "    named_bar(7, 512);   // every tile consumed: the ring is free")
kr("    named_bar(7, 384);\n    if (w == 0) {", "    named_bar(7, 512);\n    if (w == 0) {")
kr("        float mk[3], wk[3];", "        float mk[4], wk[4];")
kr("    float* stg = reinterpret_cast<float*>(ring);   // [2][38][128]", "    float* stg = reinterpret_cast<float*>(ring);   // [3][38][128]")
kr("        for (int k = 1; k < 3; k++) mk[k] = stg[((k - 1) * 38 + 36 + hf) * 128 + wtid];", "        for (int k = 1; k < 4; k++) mk[k] = stg[((k - 1) * 38 + 36 + hf) * 128 + wtid];")
kr("        const float mm = fmaxf(fmaxf(mk[0], mk[1]), mk[2]);", "        const float mm = fmaxf(fmaxf(mk[0], mk[1]), fmaxf(mk[2], mk[3]));")
kr("        for (int k = 0; k < 3; k++) wk[k] = (mk[k] == -INFINITY) ? 0.f : ex2(mk[k] - mm);", "        for (int k = 0; k < 4; k++) wk[k] = (mk[k] == -INFINITY) ? 0.f : ex2(mk[k] - mm);")
kr("            for (int k = 1; k < 3; k++) v = fmaf(stg[((k - 1) * 38 + c) * 128 + wtid], wk[k], v);", "            for (int k = 1; k < 4; k++) v = fmaf(stg[((k - 1) * 38 + c) * 128 + wtid], wk[k], v);")
kr("        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);\n      }\n    }\n  }\n  if (!(tid < 128)) cluster_wait();",
   "        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);\n      }\n    }\n    asm volatile(\"setmaxnreg.dec.sync.aligned.u32 96;\\n\" ::: \"memory\");\n  }\n  if (!(tid < 128)) cluster_wait();")
kr("  for (int ri = tid >> 5; ri < nmine; ri += 512 / 32) {", "  for (int ri = tid >> 5; ri < nmine; ri += 640 / 32) {")
kr("    constexpr int G = 1, LPR = 8, RPR = 512 / LPR;", "    constexpr int G = 1, LPR = 8, RPR = 640 / LPR;")
kr("    for (int r0 = 0; r0 < nmine; r0 += 512 / 8) {", "    for (int r0 = 0; r0 < nmine; r0 += 640 / 8) {")
s = s[:b] + k + "\n" + s[b:]
# launch: bit 40 -> the four-consumer kernel (640 threads, one more V^T buffer)
def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)
rep("""    cudaFuncSetAttribute(k3, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem3);
    cudaFuncSetAttribute(k3, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchKernelEx(&cfg, k3, p, (int)chunk);""",
"""    const bool w4 = (pt_prefetch >> 40) & 1;
    if (w4 && ((window == 0 && B == 1 && K == 15 && Hkv == 2 && page_shift == 0 && (chunk + TILE - 1) / TILE <= 2 * G3S_FULL) || (g3fx && (C == 2 || C == 3)))) {
      auto k4 = window == 0 ? attn8g4_kernel<true, false, true> : (C == 3 ? attn8g4_kernel<false, false, false, 3, true> : attn8g4_kernel<false, false, false, 2, true>);
      cfg.blockDim = dim3(640, 1, 1);
      cfg.dynamicSmemBytes = smem3 + H_VT;
      cudaFuncSetAttribute(k4, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(smem3 + H_VT));
      cudaFuncSetAttribute(k4, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      cudaLaunchKernelEx(&cfg, k4, p, (int)chunk);
      return;
    }
    cudaFuncSetAttribute(k3, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem3);
    cudaFuncSetAttribute(k3, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchKernelEx(&cfg, k3, p, (int)chunk);""")
rep("G3_E2 = False            # verify1 full", "G3_W4 = False            # attn8g3 instances (verify1 full, verify16/32 sliding) with four consumer warpgroups (attn8g4, bit 40)\nG3_E2 = False            # verify1 full")
rep("                  | ((1 << 55) if (G3_E2 and headf and length == 8 and batch == 1) else 0)",
    "                  | ((1 << 55) if (G3_E2 and headf and length == 8 and batch == 1) else 0)\n                  | ((1 << 40) if (G3_W4 and length == 8 and (cfg[\"window\"] or headf) and G3 and batch in G3_BATCHES) else 0)")
open(dst, "w").write(s)
print("wrote", dst)
