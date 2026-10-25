# Build scratch/attn8p.cu from scratch/attn8q.cu (prologue, gather helpers, merge) plus the attn8p roles.
q = open("scratch/attn8q.cu").read()
kstart = q.index("__global__ void __launch_bounds__(QN, 1) attn8q_kernel")
split = q.index("  if (wg == 0) {\n    asm volatile(\"setmaxnreg.dec.sync.aligned.u32 24;")
mstart = q.index("  // ---- 5. merge this CTA's rows")
pro = q[kstart:split]
merge = q[mstart:]
R = [
 ("__global__ void __launch_bounds__(QN, 1) attn8q_kernel(Params p, int chunk) {", "__global__ void __launch_bounds__(XN, 1) attn8x_kernel(Params p, int chunk) {"),
 ("""  uint8_t* kring = smem;                                                 // [Q_ST][2][64][64] e4m3, 64B-swizzled
  uint8_t* vland = kring + Q_ST * KSTAGE;                                // [Q_ST][2][64][64] e4m3, 64B-swizzled
  uint8_t* vt = vland + Q_ST * KSTAGE;                                   // [4][72][64] e4m3 V^T + ones rows, one per consumer
  int* idxr = reinterpret_cast<int*>(vt + 4 * VT_BYTES);                 // [2*Q_ST][TILE]: entry 4*ftk + k = token ftk + 16k
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * Q_ST * TILE);      // [2][64][64] e4m3""",
  """  uint8_t* kring = smem;                                                 // [X_ST][2][64][64] e4m3, 64B-swizzled
  uint8_t* vland = kring + X_ST * KSTAGE;                                // [X_NVL][2][64][64] e4m3, 64B-swizzled
  uint8_t* vt = vland + X_NVL * KSTAGE;                                  // [X_NVT][2][72][64] e4m3 V^T + ones rows
  uint8_t* xp = vt + X_NVT * VTS;                                        // [X_NX][2][64][64] e4m3 P tiles, 64B-swizzled
  int* idxr = reinterpret_cast<int*>(xp + X_NX * KSTAGE);                // [2*X_ST][TILE]: entry 4*ftk + k = token ftk + 16k
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * X_ST * TILE);      // [2][64][64] e4m3"""),
 ("""  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);         // full[Q_ST], empty[Q_ST], rx
  int* s_flag = reinterpret_cast<int*>(bars + 2 * Q_ST + 1);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * Q_ST + 2);       // [8] cache rows of the new tokens""",
  """  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);         // kfull, kempty [X_ST], vlfree [X_NVL], xfull, xempty [X_NX], rx
  constexpr int NBAR = 2 * X_ST + X_NVL + 2 * X_NX + 1;
  int* s_flag = reinterpret_cast<int*>(bars + NBAR);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + NBAR + 1);           // [8] cache rows of the new tokens"""),
 ("""  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + Q_ST);
  const uint32_t rxbar = smem_u32(bars + 2 * Q_ST);""",
  """  const uint32_t kfull0 = smem_u32(bars), kempty0 = kfull0 + 8 * X_ST, vlfree0 = kempty0 + 8 * X_ST;
  const uint32_t xfull0 = vlfree0 + 8 * X_NVL, xempty0 = xfull0 + 8 * X_NX, rxbar = xempty0 + 8 * X_NX;"""),
 ("""    for (int i = 0; i < Q_ST; i++) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, 2); }""",
  """    for (int i = 0; i < X_ST; i++) { mbar_init(kfull0 + 8 * i, 1); mbar_init(kempty0 + 8 * i, 8); }
    for (int i = 0; i < X_NVL; i++) mbar_init(vlfree0 + 8 * i, 4);
    for (int i = 0; i < X_NX; i++) { mbar_init(xfull0 + 8 * i, 8); mbar_init(xempty0 + 8 * i, 4); }"""),
 ("const uint32_t kst = kring_u + (tl % Q_ST) * KSTAGE, vst = vland_u + (tl % Q_ST) * KSTAGE;", "const uint32_t kst = kring_u + (tl % X_ST) * KSTAGE, vst = vland_u + (tl % X_NVL) * KSTAGE;"),
 ("for (int tl = 0; tl < 2 * Q_PD; tl++) issue_idx(tl);", "for (int tl = 0; tl < 2 * X_PD; tl++) issue_idx(tl);"),
 ("for (int tl = 0; tl < Q_PD; tl++) { issue_gather(tl, false); cp_commit(); }", "for (int tl = 0; tl < X_PD; tl++) { issue_gather(tl, false); cp_commit(); }"),
 ("""  named_bar(1, QN);    // the q staging (overlapping the V^T buffers) is consumed
  for (int k = tid; k < 4 * 32; k += QN)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vt + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);""",
  """  named_bar(1, XN);    // the q staging (overlapping the V^T ring) is consumed
  for (int k = tid; k < X_NVT * 2 * 32; k += XN)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vt + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);"""),
 ("""    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }""", """    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  ntiles += ntiles & 1;   // the consumers step two tiles per loop trip (a padding tile is zero-filled and masked)"""),
]
R.append(("""  uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);                   // [nmine][128]""",
  """  float* xal = sinv + 32;                                                // [X_NX][2][64] rescale factors of a P tile's rows
  int* xfl = reinterpret_cast<int*>(xal + X_NX * 2 * 64);                // [X_NX][2][4] per-warp rescale flags
  float* mfin = reinterpret_cast<float*>(xfl + X_NX * 2 * 4);            // [2][64] final reference max per row
  uint8_t* gs = reinterpret_cast<uint8_t*>(mfin + 128);                  // [nmine][128]"""))
for a, b in R:
    assert pro.count(a) == 1, a[:80]
    pro = pro.replace(a, b)
pro = pro.replace("(tl % (2 * Q_ST))", "(tl % (2 * X_ST))")
pro = pro.replace("QN", "XN")
assert "Q_" not in pro, [l for l in pro.split("\n") if "Q_" in l]
roles = open("scratch/attn8x_roles.cu").read()
merge = merge.replace("QN", "XN")
head = """// q_len 8, long full-attention ranges, both heads per CTA, XQA-style roles: warpgroup 0 gathers full K/V rows,
// warpgroup 1 writes V^T and runs P.V for both heads (A = P from shared memory), warpgroups 2 and 3 run Q.K^T and
// the softmax of one KV head each and store P (e4m3) to shared memory: the softmax warps never wait on P.V.
constexpr int XN = 4 * 128, X_ST = 8, X_NVL = 6, X_NVT = 2, X_NX = 3, X_PD = 5;
DEVI void wgmma_ss_n72(float (&d)[36], uint64_t da, uint64_t db) {
  asm volatile(
    "{\\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
    "%36, %37, 1, 1, 1;\\n}\\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35])
    : "l"(da), "l"(db));
}
"""
open("scratch/attn8x.cu", "w").write(head + pro + roles + merge)
print("ok")
