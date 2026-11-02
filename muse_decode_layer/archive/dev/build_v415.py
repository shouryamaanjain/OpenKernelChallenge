"""v415 PSR (pooler-side routing, T = 1): the pooler wgemmc streams its router rows first (rsig ordering, as v271 ERT) and
an extra routing warp in the last CTA polls the per-CTA router counter, computes the top-8 (FASTR keys: bit-identical to
moe8's FR routing), writes ids / wts and two release-stored packed id words (rsig[1], rsig[2]; nonzero because the 8 ids
are distinct). moe8 (FR + FASTR, grid bit 57) polls those words BEFORE its PDL wait, builds its tables and lets the
producer issue the first weight stages pre-wait (ECAP gating via bits 46-48); the p tile load moves after the PDL wait.
usage: python dev/build_v415.py IN OUT"""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, cnt, old[:120])
    s = s.replace(old, new)


# ---------------- wgemmc: PSR template flag, routing warp, launcher, host entry ----------------
rep("""template <int TN, int S, bool MS = false>
__global__ void __launch_bounds__(320, 1)
wgemmc_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
int* __restrict__ rsig) {""",
"""struct WcPsr { const float* rbias; int* ids; float* wts; const int* ls; };
template <int TN, int S, bool MS = false, bool PSR = false>
__global__ void __launch_bounds__(320 + 32 * PSR, 1)
wgemmc_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
int* __restrict__ rsig, const WcPsr ps) {""")

# routing warp: right after the barrier init's __syncthreads, before the producer warp
old = """__syncthreads();
if (warp == 8) {
if (lane == 0) {
const int npre = npre_;"""
rep(old, """__syncthreads();
if constexpr (PSR) {
if (warp == 10) {   // v415 PSR: T = 1 routing as soon as every CTA has drained its router rows
if (blockIdx.x != gridDim.x - 1 || rsig == nullptr) return;
if (lane == 0) {
int f;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(rsig) : "memory");
if (f >= (int)gridDim.x) break;
__nanosleep(64);
}
}
__syncwarp();
const unsigned FM = 0xffffffffu;
float sc[8];
uint32_t kk[8];
#pragma unroll
for (int k = 0; k < 8; k++) {
const float lg = __ldcg(out1 + k * 32 + lane);
sc[k] = __fdividef(1.f, 1.f + __expf(-lg * 0.1767766952966369f));
kk[k] = (f2ord(sc[k] + __ldg(ps.rbias + k * 32 + lane)) & 0xFFFFFF00u) | (uint32_t)(255 - (k * 32 + lane));
}
uint32_t thr = 0xFFFFFFFFu, mine = 0u;
#pragma unroll
for (int r = 0; r < 8; r++) {
uint32_t m = 0u;
#pragma unroll
for (int k = 0; k < 8; k++) m = max(m, kk[k] < thr ? kk[k] : 0u);
thr = __reduce_max_sync(FM, m);
mine = lane == r ? thr : mine;
}
const int e = 255 - (int)(mine & 0xFFu), owner = e & 31, slot = e >> 5;
float sv = 0.f;
#pragma unroll
for (int k = 0; k < 8; k++) {
const float xv = __shfl_sync(FM, sc[k], owner);
sv = slot == k ? xv : sv;
}
float tot = lane < 8 ? sv : 0.f;
tot += __shfl_xor_sync(FM, tot, 1);
tot += __shfl_xor_sync(FM, tot, 2);
tot += __shfl_xor_sync(FM, tot, 4);
const unsigned eb = lane < 8 ? ((unsigned)e << (8 * (lane & 3))) : 0u;
const unsigned w0 = __reduce_or_sync(FM, lane < 4 ? eb : 0u), w1 = __reduce_or_sync(FM, (lane >= 4 && lane < 8) ? eb : 0u);
if (lane < 8) { ps.ids[lane] = e; ps.wts[lane] = __fdividef(sv, tot + 1e-15f); }
__threadfence();
__syncwarp();
if (lane == 0) asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(rsig + 1), "r"(w0) : "memory");
if (lane == 1) asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(rsig + 2), "r"(w1) : "memory");
return;
}
}
if (warp == 8) {
if (lane == 0) {
const int npre = npre_;""")

rep("""template <int TN, int S, bool MS = false>
static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs) {
constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024;
auto k = wgemmc_kernel<TN, S, MS>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs);
}""",
"""template <int TN, int S, bool MS = false, bool PSR = false>
static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs, WcPsr ps = WcPsr{}) {
constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024;
auto k = wgemmc_kernel<TN, S, MS, PSR>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
launch_pdl(k, dim3(132), dim3(320 + 32 * PSR), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs, ps);
}
void wgemmc_psr(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1,
int64_t N, int64_t N0, int64_t N1, int64_t prew, torch::Tensor rsig, torch::Tensor rbias, torch::Tensor ids, torch::Tensor wts,
torch::Tensor ls) {
TORCH_CHECK(x.size(0) == 1 && N0 % 128 == 0 && N > N0 && N1 == 256 && rsig.numel() >= 4 && rsig.scalar_type() == at::kInt,
"wgemmc_psr: T = 1, router rows after the pooler rows, 4 int flags");
CUtensorMap xm;
make_map_rows(&xm, x.data_ptr(), 1, (int)x.size(1), 8);
WcPsr ps{rbias.data_ptr<float>(), ids.data_ptr<int>(), wts.data_ptr<float>(), ls.data_ptr<int>()};
const int ssel = (int)((prew >> 16) & 3);
auto go = [&](auto launch) {
launch(xm, (const unsigned char*)wpk.data_ptr(), out0.data_ptr<float>(), out1.data_ptr<float>(), 1, (int)N, (int)x.size(1),
(int)N0, (int)N1, (float4*)nullptr, 0, (int)prew, esc_off.data_ptr<int>(), (const int4*)esc.data_ptr<int>(),
(const __nv_bfloat16*)x.data_ptr(), rsig.data_ptr<int>(), ps);
};
if (ssel == 1) go(wgemmc_launch<8, 8, false, true>);
else if (ssel == 2) go(wgemmc_launch<8, 6, false, true>);
else go(wgemmc_launch<8, 10, false, true>);
}""")

rep("""void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig);
""", """void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig);
void wgemmc_psr(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, int64_t prew, torch::Tensor rsig, torch::Tensor rbias, torch::Tensor ids, torch::Tensor wts, torch::Tensor ls);
""")
rep('functions=["wgemmc", "wgemm", ', 'functions=["wgemmc", "wgemmc_psr", "wgemm", ')

# ---------------- moe8: PSR mode ----------------
rep("""const int* rflag;
int ecap;
};""", """const int* rflag;
int ecap;
int psr;
const int* psrw;
};""")
rep("""if (!rdry) {
if (p.rflag) {
if (lane == 0) {
int f;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(p.rflag) : "memory");
if (f >= p.T) break;
__nanosleep(64);
}
}
__syncwarp();
} else {""", """if (!rdry) {
if (p.psr) {   // v415 PSR: the pooler's routing warp release-stores two nonzero packed id words
uint32_t w = 0u;
if (lane < 2)
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(w) : "l"(p.psrw + 1 + lane) : "memory");
if (w != 0u) break;
__nanosleep(32);
}
const uint32_t wl = __shfl_sync(FULL, w, (lane >> 2) & 1);
fr_e = lane < 8 ? (int)((wl >> (8 * (lane & 3))) & 255u) : -1;
} else if (p.rflag) {
if (lane == 0) {
int f;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(p.rflag) : "memory");
if (f >= p.T) break;
__nanosleep(64);
}
}
__syncwarp();
} else {""")
rep("""if (p.froute) {
if (lane == 0 && !rdry) tma_load_ef(smem_u32(frp), p.pp, HD * 4, bars_s + FRB * 8, l2_evict_normal());
float lg[8], sc[8];""", """if (p.froute && !p.psr) {
if (lane == 0 && !rdry) tma_load_ef(smem_u32(frp), p.pp, HD * 4, bars_s + FRB * 8, l2_evict_normal());
float lg[8], sc[8];""")
# after the routing pass loop: PSR does its PDL wait + p tile load here
old = """if (p.froute) {
float ssq = 0.f;"""
rep(old, """if (p.psr) {   // v415 PSR: tables (and the first weight stages) went out pre-wait; p is final only after the wait
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (lane == 0) tma_load_ef(smem_u32(frp), p.pp, HD * 4, bars_s + FRB * 8, l2_evict_normal());
}
if (p.froute) {
float ssq = 0.f;""")
rep("""if (p.froute) {
} else if (p.xbulk) {""", """if (p.froute) {
if (p.psr && p.ecap > 0) bwait = true;   // v415: at most ECAP pre-wait stages before the consumers' x
} else if (p.xbulk) {""")
# host
rep("""p.pp = pp.data_ptr<float>(); p.lg = lg.data_ptr<float>(); p.rbias = rbias.data_ptr<float>(); p.gain = gain.data_ptr<float>();""",
"""p.psr = (int)((grid_psr >> 57) & 0x1);
if (p.psr) {
TORCH_CHECK(p.froute && p.fastr && lg.numel() >= 4 && lg.scalar_type() == at::kInt, "moe8 PSR: FR + FASTR + 4 int flags");
p.psrw = lg.data_ptr<int>(); p.lg = nullptr; p.ecap = (int)((grid_psr >> 46) & 0x7); p.dryr = 0;
} else p.lg = lg.data_ptr<float>();
p.pp = pp.data_ptr<float>(); p.rbias = rbias.data_ptr<float>(); p.gain = gain.data_ptr<float>();""")
rep("""m8::Params p = {};
p.cap = (int)((grid >> 16) & 0xFF);""", """m8::Params p = {};
const int64_t grid_psr = grid;
p.cap = (int)((grid >> 16) & 0xFF);""")

# ---------------- python: knobs + T = 1 call sites ----------------
rep("""_ERT = int(os.environ.get("MUSE_ERT", "0"))""", """_ERT = int(os.environ.get("MUSE_ERT", "0"))
_PSR = int(os.environ.get("MUSE_PSR", "1"))   # v415: T = 1 routing inside the pooler (routing warp), moe8 tables pre-wait
_PSR_ECAP = int(os.environ.get("MUSE_PSR_ECAP", "0"))   # v415: moe8 weight stages allowed before the consumers' x (0 = no cap)""")
rep("""        ert = bool(_ERT and _MOE8 and T == 1 and T <= _MOE8_MAXT and not _MOE8_FUSE2)
        ws0 = st["ws0"][:nz + (4 if ert else 0)]
        rfl = ws0[nz:nz + 4].view(torch.int32) if ert else st["nozi"]""",
"""        ert = bool(_ERT and _MOE8 and T == 1 and T <= _MOE8_MAXT and not _MOE8_FUSE2)
        psr = bool(_PSR and not ert and _M8FR and _M8FASTR and _MOE8 and T == 1 and T <= _MOE8_MAXT and _UCZ and T > _RIKMAX
                   and not _MOE8_FUSE2 and _MOEH == 0)
        ws0 = st["ws0"][:nz + (4 if (ert or psr) else 0)]
        rfl = ws0[nz:nz + 4].view(torch.int32) if (ert or psr) else st["nozi"]""")
rep("""    if T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""",
"""    ids = torch.empty((T, TOP_K), device=dev, dtype=torch.int32)
    wts = torch.empty((T, TOP_K), device=dev, dtype=torch.float32)
    if T <= GEMV_MAX_T and psr:
        ext.wgemmc_psr(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS,
                       (_PREW_E if (_BND4_ET and T <= 8) else _PREW) | (_pc_field(T) << 8) | (_PSS << 16), rfl, st["router_bias"], ids, wts,
                       data["local_start"])
    elif T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""")
rep("""        pr = _gemm(st, "pr", h, torch.empty((T, D_EXPERT + 2 * N_EXPERTS), device=dev, dtype=torch.float32))
    ids = torch.empty((T, TOP_K), device=dev, dtype=torch.int32)
    wts = torch.empty((T, TOP_K), device=dev, dtype=torch.float32)""",
"""        pr = _gemm(st, "pr", h, torch.empty((T, D_EXPERT + 2 * N_EXPERTS), device=dev, dtype=torch.float32))""")
rep("""| (((1 << 45) | (min(_ECAP, 7) << 46)) if ert else 0),
                        p if fr else _NOZERO[0], (logits if fr else (rfl if ert else _NOZERO[0])),""",
"""| (((1 << 45) | (min(_ECAP, 7) << 46)) if ert else 0) | (((1 << 57) | (min(_PSR_ECAP, 7) << 46)) if (psr and fr) else 0),
                        p if fr else _NOZERO[0], (rfl if (psr and fr) else logits if fr else (rfl if ert else _NOZERO[0])),""")
open(dst, "w").write(s)
print(dst, len(s.encode()))
