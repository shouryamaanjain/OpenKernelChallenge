# Drop-in patch for muse_decode_layer's embedded dg (PX_SRC, sub_final48.py lineage), from muse_bf16_proj:
#   python3 dl_dg_rs_patch.py <in.py> <out.py>
# Adds dg's RS path (code + 1000: A = this warp's 16 tokens x k16 of the 128B-swizzled x tile by ldmatrix.x4 into
# registers, wgmma m64nNk16 RS; only B = W uses the wgmma smem descriptor path) and the instantiation DGPR(128, 80, 4, 7)
# = code 1107 (RS + push, STG 7). H200 judge (muse_bf16_proj, 194 runs): qkv m=128 dg (128,80,4,1107) 14.41 us (n=98) vs
# (128,80,4,107) 14.68 us (n=7); same-run tuner 1107 ~0.3 us ahead of 107. Kernel code = ours (production since Oct 31,
# exact and deterministic over 200 paired calls). Every replacement is anchored and asserted unique.
import sys
SRC, DST = sys.argv[1], sys.argv[2]
s = open(SRC).read()
n0 = len(s.encode())
def sub1(old, new):
    global s
    c = s.count(old)
    assert c == 1, (c, old[:80])
    s = s.replace(old, new)
HELPERS = 'DEV void ldsm_x4(uint32_t* r, uint32_t addr) {\nasm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));\n}\ntemplate <int N> DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int acc);\ntemplate <> DEV void wgmma_rs<80>(float* d, const uint32_t* a, uint64_t db, int acc) {\nasm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %45, 0;\\n"\n"wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\\n}\\n"\n: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])\n: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));\n}\n'
# 1. ldmatrix + wgmma RS m64n80k16 in namespace dg (right before its Geo)
sub1("template <int MT, int NC, int CL, int STG, bool PUSH = false>\nstruct Geo {\nstatic constexpr int XT = MT * 128;\n",
     HELPERS + "template <int MT, int NC, int CL, int STG, bool PUSH = false>\nstruct Geo {\nstatic constexpr int XT = MT * 128;\n")
# 2. RS template flag on dg::kern
sub1("template <int MT, int NC, int CL, int STG, bool PUSH = false>\n__global__ void __launch_bounds__((MT / 64 + 1) * 128, 1)\nkern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, __nv_bfloat16* __restrict__ out,",
     "template <int MT, int NC, int CL, int STG, bool PUSH = false, int RS = 0>\n__global__ void __launch_bounds__((MT / 64 + 1) * 128, 1)\nkern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, __nv_bfloat16* __restrict__ out,")
# 3. the RS main-loop path
sub1("wg_fence();\n#pragma unroll\nfor (int k = 0; k < 4; k++) wgmma_ss<NC>(acc, make_desc(xa + k * 32), make_desc(wa + k * 32), (s | k) != 0);\nwg_commit();\n",
     "if constexpr (RS) {\nconst int lw = (tid & 127) >> 5, ll = tid & 31;\nconst int row = lw * 16 + (ll & 7) + ((ll >> 3) & 1) * 8;\nuint32_t af[4][4];\n#pragma unroll\n"
     "for (int k = 0; k < 4; k++) ldsm_x4(af[k], xa + row * 128 + ((((2 * k) + (ll >> 4)) ^ (row & 7)) << 4));\nwg_fence();\n#pragma unroll\n"
     "for (int k = 0; k < 4; k++) wgmma_rs<NC>(acc, af[k], make_desc(wa + k * 32), (s | k) != 0);\n} else {\nwg_fence();\n#pragma unroll\n"
     "for (int k = 0; k < 4; k++) wgmma_ss<NC>(acc, make_desc(xa + k * 32), make_desc(wa + k * 32), (s | k) != 0);\n}\nwg_commit();\n")
# 4. host: RS for codes >= 1000, the DGPR instantiation (code 1107)
sub1("auto kf = dg::kern<mt, nc, cl, stg, push>;", "auto kf = dg::kern<mt, nc, cl, stg, push, ((code) >= 1000)>;")
sub1("DGP(128, 80, 4, 7)\nTORCH_CHECK(false, \"dg: no instantiation",
     "DGP(128, 80, 4, 7)\n#define DGPR(mt, nc, cl, stg) DGX(mt, nc, cl, stg, true, (stg + 1100))\nDGPR(128, 80, 4, 7)\nTORCH_CHECK(false, \"dg: no instantiation")
open(DST, "w").write(s)
print(f"{SRC} -> {DST}: {n0} -> {len(s.encode())} bytes (+{len(s.encode()) - n0})")
