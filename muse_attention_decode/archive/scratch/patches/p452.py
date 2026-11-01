# p452: BALQ -- balanced verify16/32 full (attn8bq_kernel, scratch/attn8bq.cu): bit 56 + (clusters / 2) in bits 57..62,
# python Q_BAL / Q_BAL_BATCHES; counter buffer enlarged for the done counters (counter + 8 B).
# usage: p452.py SRC DST MODNAME
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:90])
    s = s.replace(old, new)
kern = open("scratch/attn8bq.cu").read()
marker = "// ---------------------------------------------------------------- q_len 8, one KV head per CTA\n"
rep(marker, kern + "\n" + marker)
rep("""      auto kq = rc == 2 ? (e2 == 1 ? attn8q_kernel<104, 0, 1, 2>""",
"""      if (((pt_prefetch >> 56) & 1) && C == 2 && Hkv == 2 && page_shift == 0 && B <= 32) {   // BALQ
        cfg.gridDim = dim3(2, (unsigned)(2 * ((pt_prefetch >> 57) & 63)), 1);
        auto kb = ((pt_prefetch >> 41) & 1) ? attn8bq_kernel<104, true> : ((pt_prefetch & 131072) ? attn8bq_kernel<112> : attn8bq_kernel<104>);
        cudaFuncSetAttribute(kb, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemq);
        cudaFuncSetAttribute(kb, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        cudaLaunchKernelEx(&cfg, kb, p, (int)chunk);
        return;
      }
      auto kq = rc == 2 ? (e2 == 1 ? attn8q_kernel<104, 0, 1, 2>""")
rep("counter = torch.zeros(2 * batch * hkv * C, dtype=torch.int32, device=dev)",
    "counter = torch.zeros(2 * batch * hkv * C + 16 * batch + 64, dtype=torch.int32, device=dev)")
rep("G3_E2 = False            # verify1 full", "Q_BAL = False            # verify16/32 full: balanced work (attn8bq, bit 56; clusters / 2 in bits 57..62)\nQ_BAL_BATCHES = (16, 32)\nG3_E2 = False            # verify1 full")
rep("                  | ((1 << 55) if (G3_E2 and headf and length == 8 and batch == 1) else 0)",
    "                  | ((1 << 55) if (G3_E2 and headf and length == 8 and batch == 1) else 0)\n"
    "                  | (((1 << 56) | ((min(66, caps1.get(2, 0)) // 2) << 57)) if (Q_BAL and ATTN8Q and length == 8 and not cfg[\"window\"] and batch in Q_BAL_BATCHES\n"
    "                     and batch in SPLITPROD_BATCHES and page == 1 and hkv == 2 and C == 2 and batch <= 32 and caps1.get(2, 0) >= K * batch) else 0)")
open(dst, "w").write(s)
print("wrote", dst)
