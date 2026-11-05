# H200 probe: a check-run file that, at import, records globaltimer timelines (per CTA) and times config sweeps
# of the batch-1 shapes with judge-style cold-L2 graph replays, printing a compact report into the run log.
# Usage: python3 make_probe.py <submission.py> <probe.py> <probe-body.py>
import re, sys
src, dst, body_py = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(src).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_probe"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()",
              "DEVI unsigned long long gtime() { unsigned long long t; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t)); return t; }\n"
              "#define STAMPT(i, cond) if (cond) p.dbg[(blockIdx.y * gridDim.x + blockIdx.x) * 32 + (i)] = gtime()\n"
              "#define STAMP(i) STAMPT(i, threadIdx.x == 0)\n"
              "DEVI int cluster_rank()", 1)


def patch_kernel(s, start, end, edits):
    k0 = s.index(start)
    k1 = s.index(end, k0)
    body = s[k0:k1]
    for kind, anchor, text in edits:
        if isinstance(anchor, (list, tuple)):
            anchor = next((a for a in anchor if a in body), anchor[0])
        assert anchor in body, (start[:40], anchor[:80])
        if kind == "after":
            body = body.replace(anchor, anchor + text, 1)
        elif kind == "before":
            body = body.replace(anchor, text + anchor, 1)
        elif kind == "before_last":
            i = body.rindex(anchor)
            body = body[:i] + text + body[i:]
    return s[:k0] + body + s[k1:]


# q_len 1 kernel
s = patch_kernel(s, "__global__ void __launch_bounds__(NTHR, 2) attn_kernel(Params p, int chunk) {",
                 "__global__ void __launch_bounds__(NT8, 1) attn8_kernel", [
    ("after", "attn_kernel(Params p, int chunk) {\n", "  STAMP(0);\n  if (threadIdx.x == 0) p.dbg[(blockIdx.y * gridDim.x + blockIdx.x) * 32 + 20] = clock64();\n"),
    ("after", ["  const bool has_new = p1 > s;\n  cp_wait<1>();\n  __syncthreads();\n", "  cp_wait<NPRE + 1>();   // the prologue rows (the oldest group) landed\n  __syncthreads();\n"], "  STAMP(1);\n"),
    ("after", ["  cp_wait<0>();\n  __syncthreads();\n  // the first tiles' gathers fly while the query/key/value rows are prepared\n", "  const float cs = p.qk_scale * ks * 1.4426950408889634f;\n"], "  STAMP(2);\n"),
    ("before", ["  __syncthreads();\n  if (has_new) patch_new();\n", "  __syncthreads();\n  if (has_new && p.window != 0) patch_new();\n"], "  STAMP(3);\n"),
    ("after", "    __syncthreads();   // tile it landed everywhere; everyone is done with tile it - 1, whose slot is refilled\n",
     "    if (it == 0) STAMP(4);\n    if (it == 1) STAMP(5);\n    if (it == ntiles - 1) STAMP(6);\n"),
    ("before", "  // ---- 4. push this warp's partial rows to the CTAs that merge them\n", "  STAMP(7);\n"),
    ("after", "  cluster_wait();\n  const uint32_t rx_base = smem_u32(RX), bar_base = smem_u32(rxbar);\n", "  STAMP(8);\n"),
    ("after", "  mbar_wait(smem_u32(rxbar), 0);\n", "  STAMP(9);\n"),
    ("before", "  if (p.K == 1) return;", "  STAMP(10);\n  if (threadIdx.x == 0) p.dbg[(blockIdx.y * gridDim.x + blockIdx.x) * 32 + 21] = clock64();\n"),
    ("after", "  if (s_flag[0] == 0) return;\n", "  STAMP(11);\n"),
    ("before_last", "  }\n}\n", "    STAMP(12);\n"),
])

# head kernel (one KV head per CTA, gatherer / transposer / 2 consumers)
s = patch_kernel(s, "__global__ void __launch_bounds__(NTG, 1) attn8g_kernel(Params p, int chunk) {",
                 "}  // namespace", [
    ("after", "attn8g_kernel(Params p, int chunk) {\n", "  STAMP(0);\n"),
    ("after", ["  const bool has_new = p1 > s;\n  cp_wait<1>();\n  __syncthreads();\n", "    named_bar(2, NTG - 128);   // the prologue rows landed\n"], "  STAMPT(1, threadIdx.x == 0 || threadIdx.x == 128);\n"),
    ("after", "    asm volatile(\"bar.sync 4, 128;\\n\" ::: \"memory\");   // every producer thread's page-table entries landed\n", "    STAMP(2);\n"),
    ("after", "  fence_async_smem();\n  __syncthreads();\n\n  const int safe_lo", ""),
    ("before", "  const int safe_lo = p.window ? (s + L - p.window) : -2147483647;\n  const int safe_hi = min(p1, s + 1);\n  if (wg == 0) {\n    // ---- 3g. gatherer",
     "  STAMP(3);\n"),
    ("after", "    issue_qk(cw);\n    wg_commit();\n    wg_wait0();\n", "    STAMPT(4, threadIdx.x == 256);\n    STAMPT(5, threadIdx.x == 384);\n"),
    ("before", "    // ---- 4c. consumer 1 hands its partial to consumer 0", "    STAMPT(6, threadIdx.x == 256);\n    STAMPT(7, threadIdx.x == 384);\n"),
    ("after", "  if (wg == 0 || wg == 1 || wg == 3) cluster_wait();\n\n  mbar_wait(rxbar, 0);\n", "  STAMP(8);\n"),
    ("before", "  if (p.K == 1) return;", "  STAMP(9);\n"),
    ("after", "  if (s_flag[0] == 0) return;\n", "  STAMP(10);\n"),
    ("before_last", "  }\n}\n", "    STAMP(11);\n"),
])

s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)')
s = s.replace("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(1024 * 32, dtype=torch.int64, device='cuda')", 1)
s = s.rstrip("\n") + "\n\n\n" + open(body_py).read()
open(dst, "w").write(s)
print("wrote", dst)
