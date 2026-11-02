# v532 = v529 + attn8q TMK (template bool, host bit 54): the gatherer fetches the K rows of whole cached tiles by TMA tensor copies
# (2-D map over the K cache as [rows, 128 B], box {128, 1}, SWIZZLE_128B = the ring's layout), one per row from gatherer threads
# 0..63 (each arrive.expect_tx(128) before its copy); the V rows stay on cp.async. Halves the gatherer's LSU work (the no-V timing
# test: -3.1% L2-hot v16f). Full barriers count 192 (128 cp.async arrivals + 64); prologue / slow tiles add 64 plain arrivals.
src = open('/home/ubuntu/okc-work/muse_attention_decode/sub_v529.py').read()
lines = src.split('\n')
def find(sub, start=0, end=None):
    for i in range(start, end if end is not None else len(lines)):
        if sub in lines[i]:
            return i
    raise SystemExit('anchor not found: ' + sub)

# includes + TMA helper
ii = find("#include <cuda_runtime.h>")
lines[ii] = "#include <cuda_runtime.h>\n#include <cuda.h>"
im = find("DEVI void mbar_arrive_expect_tx(uint32_t bar, uint32_t tx) {")
lines[im] = ("// one 2-D TMA tensor copy (box {128 B, 1 row}) into this CTA's shared memory, counted on mbarrier bar\n"
             "DEVI void tma_row(uint32_t dst, const CUtensorMap* tm, int row, uint32_t bar) {\n"
             "  asm volatile(\"cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\\n\"\n"
             "               :: \"r\"(dst), \"l\"(reinterpret_cast<uint64_t>(tm)), \"r\"(0), \"r\"(row), \"r\"(bar) : \"memory\");\n"
             "}\n" + lines[im])

t_old = "template <int CREG, int CC = 0, int E2 = 0, int RC = 0, int QPDT = QPD, bool PIPE = false>"
kq = find("__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {")
tq = find(t_old)
assert tq < kq and kq - tq < 3
lines[tq] = lines[tq].replace(t_old, "template <int CREG, int CC = 0, int E2 = 0, int RC = 0, int QPDT = QPD, bool PIPE = false, bool TMK = false>")
lines[kq] = lines[kq].replace("attn8q_kernel(Params p, int chunk) {", "attn8q_kernel(Params p, int chunk, const __grid_constant__ CUtensorMap tmk) {")
kb = find("__global__ void __maxnreg__(96) attn8bq_kernel(Params p, int chunk) {")

ib = find("\"r\"(full0 + 8 * i), \"r\"(128) : \"memory\");", kq, kb)
lines[ib] = lines[ib].replace("\"r\"(128) : \"memory\");", "\"r\"(TMK ? 192 : 128) : \"memory\");")
ip = find("if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % QS));", kq, kb)
ind = lines[ip][:len(lines[ip]) - len(lines[ip].lstrip())]
lines[ip] = lines[ip] + f"\n{ind}if (TMK && tl < ntiles && gtid < 64) mbar_arrive(full0 + 8 * (tl % QS));   // TMK: the K rows' 64 arrivals (prologue tiles copy K by cp.async)"
ik = find("cp_async16f(kst + so4[k], kb_t + off);", ip, kb)
lines[ik] = lines[ik].replace("cp_async16f(kst + so4[k], kb_t + off);", "if constexpr (!TMK) cp_async16f(kst + so4[k], kb_t + off);")
ia = find("cp_async_arrive(full0 + 8 * sl);", ik, kb)
ind = lines[ia][:len(lines[ia]) - len(lines[ia].lstrip())]
lines[ia] = (lines[ia] + f"\n{ind}if (TMK && gtid < 64) {{   // K row of token gtid by TMA (swizzled like the cp.async layout)\n"
             f"{ind}  const int e = idxr[si * TILE + 4 * (gtid & 15) + (gtid >> 4)];\n"
             f"{ind}  mbar_arrive_expect_tx(full0 + 8 * sl, 128u);\n"
             f"{ind}  tma_row(kst + (uint32_t)gtid * 128u, &tmk, e, full0 + 8 * sl);\n"
             f"{ind}}}")
isl = find("else { cp_wait<0>(); mbar_arrive(full0 + 8 * sl); }   // plain stores in the slot: release synchronously", ia, kb)
ind = lines[isl][:len(lines[isl]) - len(lines[isl].lstrip())]
lines[isl] = lines[isl] + f"\n{ind}if (TMK && gtid < 64) mbar_arrive(full0 + 8 * sl);"
src = '\n'.join(lines)

# host: the tensor map + launches pass it (all attn8q instances share the signature)
h_old = "      cudaLaunchKernelEx(&cfg, kq, p, (int)chunk);"
assert src.count(h_old) == 1
h_new = ("      CUtensorMap tmk_{};\n"
         "      if ((pt_prefetch >> 54) & 1) {   // K cache as [rows, 128 B] (page 1, 2 KV heads)\n"
         "        using EncFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,\n"
         "                                   const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,\n"
         "                                   CUtensorMapL2promotion, CUtensorMapFloatOOBfill);\n"
         "        static EncFn enc = nullptr;\n"
         "        if (!enc) { cudaDriverEntryPointQueryResult q; cudaGetDriverEntryPointByVersion(\"cuTensorMapEncodeTiled\", (void**)&enc, 12000, cudaEnableDefault, &q); }\n"
         "        const cuuint64_t dims[2] = {128, (cuuint64_t)(k_cache.numel() / 128)};\n"
         "        const cuuint64_t strides[1] = {128};\n"
         "        const cuuint32_t box[2] = {128, 1}, es[2] = {1, 1};\n"
         "        enc(&tmk_, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, (void*)k_cache.data_ptr(), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,\n"
         "            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n"
         "      }\n"
         "      cudaLaunchKernelEx(&cfg, kq, p, (int)chunk, tmk_);")
src = src.replace(h_old, h_new)
q_old = "(((pt_prefetch >> 52) & 1) ? attn8q_kernel<104, 0, 0, 0, QPD, true> : attn8q_kernel<104>)"
assert src.count(q_old) == 1
src = src.replace(q_old, "(((pt_prefetch >> 52) & 1) ? ((((pt_prefetch >> 54) & 1) && Hkv == 2 && page_shift == 0) ? attn8q_kernel<104, 0, 0, 0, QPD, true, true> : attn8q_kernel<104, 0, 0, 0, QPD, true>) : attn8q_kernel<104>)")
f_old = "Q_PIPE_BATCHES = (16, 32)\n"
assert src.count(f_old) == 1
src = src.replace(f_old, f_old + "Q_TMK = True             # attn8q (with PIPE): K rows of whole cached tiles by TMA tensor copies (bit 54)\nQ_TMK_BATCHES = (16,)\n")
k_old = "                  | ((1 << 52) if (Q_PIPE and ATTN8Q and length == 8 and not cfg[\"window\"] and batch in Q_PIPE_BATCHES and batch in SPLITPROD_BATCHES) else 0)\n"
assert src.count(k_old) == 1
src = src.replace(k_old, k_old + "                  | ((1 << 54) if (Q_TMK and Q_PIPE and ATTN8Q and length == 8 and not cfg[\"window\"] and batch in Q_TMK_BATCHES and batch in Q_PIPE_BATCHES and page == 1 and hkv == 2) else 0)\n")
assert src.count('"muse_attn_v529"') == 1
src = src.replace('"muse_attn_v529"', '"muse_attn_v532"')
open('/home/ubuntu/okc-work/muse_attention_decode/sub_v532.py', 'w').write(src)
print("sub_v532.py", len(src.encode()))
