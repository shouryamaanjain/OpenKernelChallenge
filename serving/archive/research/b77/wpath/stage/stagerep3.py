"""[b77 copy of rig/stage_b/stagerep.py: NSLOT may be any value (slot = n % NSLOT when NSLOT is not a power of
two; the original masked with NSLOT - 1, which is wrong for 3). Builds go to research/b77/wpath/stage/build.]
W-stage replica of the serving kernel's run_w (wt-next nvfp4_experts.cuh:1696-1801), adapted from
muse_moe_w4a16/bench/wgsrep.py. The consumer loop uses the serving kernel's own code: dequant() / scale2() / sel4()
(cuh:567-600), the GRAN layout (16 rows x 128 K: 1024 B codes + 128 B scales per lane-major granule), bdesc (K-major,
no swizzle, LBO 128 / SBO 256), RS wgmma m64nNVk16, GS k-steps per commit group, wg_wait<1> after each group, the
wg_wait<0> drain at the stage end and an empty-slot arrival per consumer warp. One stage = one 128-K granule.

Knobs (-D): NV tokens (wgmma N), MPW m-tiles per consumer warp (2 = today, 1 = geometry B), NWG consumer warpgroups,
NXW support warps (4 = serving: producer, reducer, loader, helper), GS, WQ (groups left in flight by each wait),
MODE 0 full | 1 decode only (A sunk by an empty asm, no wgmma) | 2 wgmma only (constant A, no code loads)
     | 3 decode + wgmma on independent operands (decode sunk, wgmma A constant),
PIPE 0 static smem data | 1 the serving ring protocol (producer TMA of the weights, loader TMA of the token tile into
the same slot, full barrier count 2, descriptor barrier producer -> loader, empty barrier count = consumer warps),
DRAMW 1 weights streamed from DRAM (per-CTA region, L2 evict_first) | 0 L2-resident weights,
DRAIN 1 wg_wait<0> at the stage end (today) | 0 no drain (the slot is released after the next stage's first group),
PP 0 | 1 ordered issue across the warpgroups (named barriers: WG w issues group g after WG w-1 issued its group g)
   | 2 start offset only (warpgroup w > 0 spins PPD cycles before its first stage),
NSLOT ring slots, SMR 1 setmaxnreg split (support 56, consumers REGC) as serving.
"""
import argparse, json, os, re, subprocess, sys, time

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(HERE, "build"))

DEFAULTS = dict(NV=64, MPW=2, NWG=2, NXW=4, GS=2, WQ=1, MODE=0, PIPE=0, DRAMW=0, DRAIN=1, PP=0, PPD=500, NSLOT=4,
                SMR=1, REGC=0, WUR=2, NUD=0)


def wgmma_src(n):
    k = n // 2
    regs = ",".join(f"%{i}" for i in range(k))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(k))
    return (f"__device__ __forceinline__ void wgmma_n{n}(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, "
            f"uint64_t desc) {{\n  asm volatile(\"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, "
            f"{{%{k},%{k + 1},%{k + 2},%{k + 3}}}, %{k + 4}, 1, 1, 1, 0;\\n\"\n  : {outs}\n  : \"r\"(a0), \"r\"(a1), "
            f"\"r\"(a2), \"r\"(a3), \"l\"(desc));\n}}\n")


KERNEL = r'''
#include <cuda_bf16.h>
#include <stdint.h>
constexpr int NCONS = NWG * 128, NTHR = NCONS + NXW * 32;
constexpr int GRAN = 1152;
constexpr int MT = NWG * 4 * MPW;          // m-tiles per stage
constexpr int WB = MT * GRAN;              // weight bytes per stage
constexpr int XB = NV * 256;               // token tile bytes per stage (NV tokens x 128 K bf16)
constexpr int SLOTB = (WB + XB + 127) / 128 * 128;
constexpr int XPASS = 8;                   // token-tile pool: 8 passes x 32 stages (L2-resident)
#if SMR
constexpr int REG_SUPPORT = 56;
constexpr int REG_CONS = REGC ? REGC : (NWG == 2 ? 224 : NWG == 3 ? 152 : 104);
#endif
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_arrive_lane0(uint32_t bar, int lane) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.s32 p, %1, 0;\n@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar), "r"(lane) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_wait_s(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAITS_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n@!p bra WAITS_%=;\n}\n" ::"r"(bar), "r"(parity), "n"(1000000) : "memory");
}
__device__ __forceinline__ uint64_t l2_evict_first() { uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol; }
__device__ __forceinline__ void tma_load_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory"); }
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
}
// serving kernel cuh:567-600, verbatim
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) { return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u; }
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
// keeps a decoded word alive for ptxas at one issued instruction: a 16-B shared store under a runtime-false predicate
__device__ __forceinline__ void sink4(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t never, uint32_t addr) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %4, 0;\n@p st.shared.v4.u32 [%5], {%0, %1, %2, %3};\n}\n"
               ::"r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(never), "r"(addr));
}
__device__ __forceinline__ void nbar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nbar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
WGMMA_DEFS

extern "C" __global__ void __launch_bounds__(NTHR, 1) rep(int nst, long long* out, float* sink, const unsigned char* gw, const unsigned char* gx) {
  extern __shared__ __align__(1024) unsigned char sm[];
  __shared__ __align__(8) uint64_t bars[3 * NSLOT];  // full, empty, descriptor (producer -> loader)
  __shared__ int zero_word;  // NUD: a 0 every thread loads, so the stage index is not provably warp-uniform
  const int tid = threadIdx.x;
  for (int i = tid; i < NSLOT * SLOTB / 4; i += NTHR)
    reinterpret_cast<uint32_t*>(sm)[i] = (uint32_t)(i * 2654435761u) & 0x3F3F3F3Fu;  // finite bf16 / sane codes
  const uint32_t b0 = smem_u32(bars), ring_s = smem_u32(sm);
  if (tid == 0) {
    zero_word = 0;
    for (int k = 0; k < NSLOT; ++k) {
      mbar_init(b0 + 8 * k, 2);                       // producer (weights) + loader (token tile)
      mbar_init(b0 + 8 * (NSLOT + k), NCONS / 32);    // one arrival per consumer warp
      mbar_init(b0 + 8 * (2 * NSLOT + k), 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int lane = tid & 31, warp = tid >> 5;
  if (tid >= NCONS) {
#if SMR
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(REG_SUPPORT));
#endif
    const int pw = warp - NCONS / 32;
    if (!PIPE || pw > 1 || lane != 0) return;
    if (pw == 0) {  // producer: weights of stage n into slot n % NSLOT
      const uint64_t pol = l2_evict_first();
      for (int n = 0; n < nst; ++n) {
        const int slot = n % NSLOT;
        mbar_wait_s(b0 + 8 * (NSLOT + slot), ((n / NSLOT) & 1) ^ 1);
        mbar_arrive(b0 + 8 * (2 * NSLOT + slot));
        mbar_expect_tx(b0 + 8 * slot, WB);
        if (DRAMW) tma_load_ef(ring_s + slot * SLOTB, gw + ((size_t)blockIdx.x * nst + n) * WB, WB, b0 + 8 * slot, pol);
        else tma_load_ef(ring_s + slot * SLOTB, gw + (size_t)((blockIdx.x * 7 + n) % 64) * WB, WB, b0 + 8 * slot, pol);
      }
    } else {  // loader: token tile of stage n after the producer's descriptor
      for (int n = 0; n < nst; ++n) {
        const int slot = n % NSLOT;
        mbar_wait_s(b0 + 8 * (2 * NSLOT + slot), (n / NSLOT) & 1);
        mbar_expect_tx(b0 + 8 * slot, XB);
        tma_load(ring_s + slot * SLOTB + WB, gx + ((size_t)(blockIdx.x % XPASS) * 32 + (n % 32)) * XB, XB, b0 + 8 * slot);
      }
    }
    return;
  }
#if SMR
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(REG_CONS));
#endif
  const int wg = warp >> 2, wi = warp & 3;
  int mt[MPW];
#pragma unroll
  for (int i = 0; i < MPW; i++) mt[i] = MPW == 2 ? 8 * wg + 4 * i + wi : 4 * wg + wi;
  float acc[MPW][NV / 2];
#pragma unroll
  for (int i = 0; i < MPW; i++)
#pragma unroll
    for (int j = 0; j < NV / 2; j++) acc[i][j] = 0.f;
  const uint32_t never = (uint32_t)(nst >> 30);  // 0 at run time, opaque to the compiler
  const int n0 = NUD ? *reinterpret_cast<volatile int*>(&zero_word) : 0;
  asm volatile("bar.sync 1, %0;" ::"n"(NCONS));
  long long t0 = clock64();
  unsigned long long g0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  if (PP == 2 && wg > 0) { const long long tw = clock64() + (long long)PPD * wg; while (clock64() < tw) {} }
  constexpr int kWUR = WUR;
#pragma unroll kWUR
  for (int st = 0; st < nst; st++) {
    // NUD 1: the slot derives from a per-thread shared-memory load, as run_w's n0 (descriptor in vector registers)
    const int slot = (NSLOT & (NSLOT - 1)) ? (int)((unsigned)(st + n0) % NSLOT) : (int)((unsigned)(st + n0) & (NSLOT - 1));
    if (PIPE) mbar_wait(b0 + 8 * slot, (st / NSLOT) & 1);
    const uint64_t d0 = bdesc(ring_s + slot * SLOTB + WB);
    uint32_t sc[MPW];
    uint4 q[MPW][2];
    if (MODE != 2) {
#pragma unroll
      for (int i = 0; i < MPW; i++) {
        const unsigned char* g = sm + slot * SLOTB + mt[i] * GRAN;
        sc[i] = *reinterpret_cast<const uint32_t*>(g + 1024 + lane * 4);
#pragma unroll
        for (int jj = 0; jj < 2; jj++) q[i][jj] = *reinterpret_cast<const uint4*>(g + jj * 512 + lane * 16);
      }
    }
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      uint32_t Sg[MPW], Sh[MPW];
      if (MODE != 2) {
#pragma unroll
        for (int i = 0; i < MPW; i++) { Sg[i] = scale2(sc[i], 2 * jj); Sh[i] = scale2(sc[i], 2 * jj + 1); }
      }
#pragma unroll
      for (int s0 = 0; s0 < 4; s0 += GS) {
        uint32_t A[GS][4 * MPW];
#pragma unroll
        for (int u = 0; u < GS; u++)
#pragma unroll
          for (int i = 0; i < MPW; i++) {
            if (MODE == 2) {
              A[u][4 * i] = 0x3F803F80u + (uint32_t)u; A[u][4 * i + 1] = 0x3F803F80u + (uint32_t)i;
              A[u][4 * i + 2] = 0x3F803F80u + (uint32_t)jj; A[u][4 * i + 3] = 0x3F803F80u + (uint32_t)s0;
            } else {
              dequant(sel4(q[i][jj], s0 + u), Sg[i], Sh[i], A[u][4 * i], A[u][4 * i + 1], A[u][4 * i + 2], A[u][4 * i + 3]);
            }
            if (MODE == 1 || MODE == 3) sink4(A[u][4 * i], A[u][4 * i + 1], A[u][4 * i + 2], A[u][4 * i + 3], never, ring_s + lane * 16);
          }
        if (MODE != 1) {
          if (PP == 1 && !(wg == 0 && st == 0 && jj == 0 && s0 == 0)) nbar_sync(2 + wg, 256);
          wg_fence();
#pragma unroll
          for (int u = 0; u < GS; u++) {
            uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) |
                            (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
            if (NUD == 2) {  // descriptor in vector registers per k-step (R2UR before each HGMMA), as run_w's SASS
              uint32_t lo = (uint32_t)desc, hi = (uint32_t)(desc >> 32);
              asm volatile("mov.b32 %0, %0;" : "+r"(lo));
              asm volatile("mov.b32 %0, %0;" : "+r"(hi));
              desc = ((uint64_t)hi << 32) | lo;
            }
#pragma unroll
            for (int i = 0; i < MPW; i++) {
              if (MODE == 3) wgmma_nNV(acc[i], 0x3F803F80u + (uint32_t)u, 0x3F803F80u + (uint32_t)i, 0x3F803F80u + (uint32_t)jj, 0x3F803F80u + (uint32_t)s0, desc);
              else wgmma_nNV(acc[i], A[u][4 * i], A[u][4 * i + 1], A[u][4 * i + 2], A[u][4 * i + 3], desc);
            }
          }
          wg_commit();
          if (PP == 1) nbar_arrive(2 + (wg + 1) % NWG, 256);
          wg_wait<WQ>();
          // no drain: the previous stage's last group has retired once this stage's first wait returns
          if (PIPE && !DRAIN && jj == 0 && s0 == 0 && st > 0)
            mbar_arrive_lane0(b0 + 8 * (NSLOT + ((NSLOT & (NSLOT - 1)) ? (int)((unsigned)(st - 1) % NSLOT) : (int)((unsigned)(st - 1) & (NSLOT - 1)))), lane);
        }
      }
    }
    if (MODE != 1 && DRAIN) wg_wait<0>();
    if (PIPE && (DRAIN || MODE == 1)) mbar_arrive_lane0(b0 + 8 * (NSLOT + slot), lane);
  }
  if (MODE != 1) wg_wait<0>();
  if (PP == 1 && wg == 0) nbar_sync(2, 256);  // the last warpgroup's final arrival
  asm volatile("bar.sync 1, %0;" ::"n"(NCONS));
  long long t1 = clock64();
  unsigned long long g1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < MPW; i++)
#pragma unroll
    for (int j = 0; j < NV / 2; j++) s += acc[i][j];
  if (s == 1234.5f) sink[tid] = s;
  if (tid == 0) { out[2 * blockIdx.x] = t1 - t0; out[2 * blockIdx.x + 1] = (long long)(g1 - g0); }
}
'''

BIND = r'''
int smem_bytes() { return NSLOT * SLOTB; }
std::vector<int64_t> attrs() {
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, rep);
  return {a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.maxThreadsPerBlock, NSLOT * SLOTB};
}
void run(int nst, torch::Tensor out, torch::Tensor sink, int grid, torch::Tensor gw, torch::Tensor gx) {
  const int smem = NSLOT * SLOTB;
  cudaFuncSetAttribute(rep, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  rep<<<grid, NTHR, smem>>>(nst, reinterpret_cast<long long*>(out.data_ptr<int64_t>()), sink.data_ptr<float>(),
                            (const unsigned char*)gw.data_ptr(), (const unsigned char*)gx.data_ptr());
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "launch failed");
}
'''
CPP = ("void run(int nst, torch::Tensor out, torch::Tensor sink, int grid, torch::Tensor gw, torch::Tensor gx);\n"
       "std::vector<int64_t> attrs();\nint smem_bytes();")


def full_cfg(kw):
    c = dict(DEFAULTS)
    c.update(kw)
    return c


def kernel_src(c):
    # knobs arrive as -DSR_<K>; short names are defined here, after any torch header (they clash with its identifiers)
    pre = "".join(f"#define {k} SR_{k}\n" for k in DEFAULTS)
    return pre + KERNEL.replace("WGMMA_DEFS", wgmma_src(c["NV"])).replace("wgmma_nNV", f"wgmma_n{c['NV']}")


def cfg_name(c):
    return "sr_" + "_".join(f"{k.lower()}{v}" for k, v in sorted(c.items()) if DEFAULTS.get(k) != v or k in ("NV", "MPW", "NWG", "MODE"))


def flags(c):
    return [f"-DSR_{k}={v}" for k, v in c.items()]


def ptxas_report(c):
    """Compile the kernel alone to a cubin with -Xptxas -v: registers, spills, warnings; SASS opcode counts."""
    d = os.path.join(HERE, "build", "cubin")
    os.makedirs(d, exist_ok=True)
    name = cfg_name(c)
    cu = os.path.join(d, name + ".cu")
    cub = os.path.join(d, name + ".cubin")
    with open(cu, "w") as f:
        f.write(kernel_src(c))
    r = subprocess.run(["nvcc", "-cubin", "-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas", "-v", *flags(c),
                        "-o", cub, cu], capture_output=True, text=True)
    log = r.stdout + r.stderr
    m = re.search(r"Used (\d+) registers", log)
    sp = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log)
    stk = re.search(r"(\d+) bytes stack frame", log)
    warns = [l.strip() for l in log.splitlines() if "warning" in l.lower()]
    sass = subprocess.run(["cuobjdump", "-sass", cub], capture_output=True, text=True).stdout
    regs = [int(x) for x in re.findall(r"\bR(\d+)\b", sass)]
    ops = {}
    for line in sass.splitlines():
        mm = re.match(r"\s+/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]+)", line)
        if mm:
            op = mm.group(1).split(".")[0]
            ops[op] = ops.get(op, 0) + 1
    with open(os.path.join(d, name + ".sass"), "w") as f:
        f.write(sass)
    return dict(ptxas_regs=int(m.group(1)) if m else None, spill_st=int(sp.group(1)) if sp else None,
                spill_ld=int(sp.group(2)) if sp else None, stack=int(stk.group(1)) if stk else None,
                max_reg_index=max(regs) if regs else None, warnings=warns, rc=r.returncode,
                ops={k: ops[k] for k in ("HGMMA", "HMUL2", "LOP3", "SHF", "IMAD", "PRMT", "LDS", "WARPGROUP", "BAR", "SYNCS", "WARPSYNC", "LDL", "STL") if k in ops},
                log=log[-3000:] if r.returncode else "")


_mods = {}


def mod(c):
    from torch.utils.cpp_extension import load_inline
    name = cfg_name(c)
    if name not in _mods:
        _mods[name] = load_inline(name=name, cpp_sources=CPP, cuda_sources="#include <torch/extension.h>\n" + kernel_src(c) + BIND,
                                  functions=["run", "attrs", "smem_bytes"],
                                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + flags(c),
                                  verbose=False)
    return _mods[name]


_BUF = {}


def buffers(nst, c):
    import torch
    wb = c["NWG"] * 4 * c["MPW"] * 1152
    need_w = 132 * nst * wb if c["DRAMW"] else 64 * wb
    xb = c["NV"] * 256 * 32 * 8
    key = "w"
    if key not in _BUF or _BUF[key].numel() < need_w:
        _BUF.pop(key, None)
        torch.cuda.empty_cache()
        _BUF[key] = torch.randint(0, 0x3F, (need_w,), dtype=torch.uint8, device="cuda")
    if "x" not in _BUF or _BUF["x"].numel() < xb:
        _BUF["x"] = torch.randint(0, 0x3F, (xb,), dtype=torch.uint8, device="cuda")
    return _BUF[key], _BUF["x"]


def measure(c, nst=512, grid=132, reps=7):
    import torch
    m = mod(c)
    out = torch.zeros(2 * grid, dtype=torch.int64, device="cuda")
    sink = torch.zeros(1024, device="cuda")
    gw, gx = buffers(nst, c)
    m.run(nst, out, sink, grid, gw, gx)  # warm
    torch.cuda.synchronize()
    cyc, ns = [], []
    for _ in range(reps):
        m.run(nst, out, sink, grid, gw, gx)
        torch.cuda.synchronize()
        o = out.view(grid, 2).double()
        cyc.append(o[:, 0].median().item() / nst)
        ns.append(o[:, 1].median().item() / nst)
    a = m.attrs()
    return dict(cyc=cyc, ns=ns, numRegs=a[0], local=a[1], smem=a[3])


def parse_cfg(s):
    kw = {}
    for part in s.split(","):
        if part:
            k, v = part.split("=")
            kw[k.strip().upper()] = int(v)
    return kw


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="compile only (no GPU timing)")
    ap.add_argument("--ptxas", action="store_true", help="ptxas -v / SASS report only")
    ap.add_argument("--nst", type=int, default=512)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--out", default=os.path.join(HERE, "results.jsonl"))
    ap.add_argument("--tag", default="")
    ap.add_argument("cfgs", nargs="+", help="comma lists of KNOB=value, e.g. NV=128,MPW=1,MODE=0")
    a = ap.parse_args()
    for s in a.cfgs:
        c = full_cfg(parse_cfg(s))
        if a.ptxas:
            r = ptxas_report(c)
            print(json.dumps(dict(cfg=s, **r)), flush=True)
            continue
        try:
            m = mod(c)
        except Exception as e:
            print(json.dumps(dict(cfg=s, error=str(e)[-2000:])), flush=True)
            continue
        if a.build:
            print("built", s, flush=True)
            continue
        r = measure(c, nst=a.nst, reps=a.reps)
        med = lambda v: sorted(v)[len(v) // 2]
        rec = dict(cfg=s, full=c, tag=a.tag, nst=a.nst, t=time.strftime("%H:%M:%S"), **r,
                   cyc_med=med(r["cyc"]), cyc_min=min(r["cyc"]), cyc_max=max(r["cyc"]),
                   ns_med=med(r["ns"]), ns_min=min(r["ns"]), ns_max=max(r["ns"]))
        print(f"{s:60s} cyc/stage {rec['cyc_med']:7.1f} [{rec['cyc_min']:.1f}-{rec['cyc_max']:.1f}]  ns/stage {rec['ns_med']:7.1f} "
              f"[{rec['ns_min']:.1f}-{rec['ns_max']:.1f}]  regs {r['numRegs']} local {r['local']} smem {r['smem']}", flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
