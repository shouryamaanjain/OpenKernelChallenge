# Watchdog build: mbarrier waits give up after ~2^32 cycles and record (line, cta, thread, bar, parity, state).
# Records at p.dbg + WD_OFF: [0] count, then 64 records of 8 int64. Applies to a timeline (tl3) build.
import re, sys
src, dst, tag = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(src).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_{tag}"', s)
helper = r'''
#define WD_OFF 65536
DEVI void mbar_wait_wd(uint32_t bar, uint32_t parity, int site, long long* wd) {
  const long long t0 = clock64();
  while (true) {
    uint32_t done;
    asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
    if (done) return;
    if (clock64() - t0 > (1ll << 32)) {
      unsigned long long st;
      asm volatile("ld.shared.b64 %0, [%1];\n" : "=l"(st) : "r"(bar) : "memory");
      const unsigned long long i = atomicAdd(reinterpret_cast<unsigned long long*>(wd), 1ull);
      if (i < 64) {
        long long* r = wd + 8 + i * 8;
        r[0] = site; r[1] = blockIdx.x; r[2] = blockIdx.y; r[3] = threadIdx.x; r[4] = bar; r[5] = parity; r[6] = (long long)st; r[7] = clock64() - t0;
      }
      return;
    }
  }
}
'''
anchor = "DEVI void named_bar(int id, int n)"
s = s.replace(anchor, helper + anchor, 1)
# route attn8v's waits through the watchdog (only inside the attn8v kernel body)
k0 = s.index("__global__ void __maxnreg__(120) attn8v_kernel(Params p, int chunk) {")
k1 = s.index("// ---------------------------------------------------------------- q_len 8, one KV head per CTA", k0)
b = s[k0:k1]
n1 = b.count("mbar_wait_cta(")
b = re.sub(r"mbar_wait_cta\(([^;]*)\);", lambda m: f"mbar_wait_wd({m.group(1)}, __LINE__, p.dbg + WD_OFF);", b)
n2 = b.count("mbar_wait(rxbar, 0);")
b = b.replace("mbar_wait(rxbar, 0);", "mbar_wait_wd(rxbar, 0, __LINE__, p.dbg + WD_OFF);")
s = s[:k0] + b + s[k1:]
s = s.replace("DBG = torch.zeros(8 * 4 * 256 * 8, dtype=torch.int64, device='cuda')", "DBG = torch.zeros(65536 + 8 + 64 * 8, dtype=torch.int64, device='cuda')")
open(dst, "w").write(s)
print("ok", n1, n2)
