# Build scratch/attn8p.cu from scratch/attn8q.cu (prologue, gather helpers, merge) plus the attn8p roles.
q = open("scratch/attn8q.cu").read()
kstart = q.index("__global__ void __launch_bounds__(QN, 1) attn8q_kernel")
split = q.index("  if (wg == 0) {\n    asm volatile(\"setmaxnreg.dec.sync.aligned.u32 24;")
mstart = q.index("  // ---- 5. merge this CTA's rows")
pro = q[kstart:split]
merge = q[mstart:]
R = [
 ("__global__ void __launch_bounds__(QN, 1) attn8q_kernel(Params p, int chunk) {", "__global__ void __launch_bounds__(RN, 1) attn8r_kernel(Params p, int chunk) {"),
 ("""  uint8_t* kring = smem;                                                 // [Q_ST][2][64][64] e4m3, 64B-swizzled
  uint8_t* vland = kring + Q_ST * KSTAGE;                                // [Q_ST][2][64][64] e4m3, 64B-swizzled
  uint8_t* vt = vland + Q_ST * KSTAGE;                                   // [4][72][64] e4m3 V^T + ones rows, one per consumer
  int* idxr = reinterpret_cast<int*>(vt + 4 * VT_BYTES);                 // [2*Q_ST][TILE]: entry 4*ftk + k = token ftk + 16k
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * Q_ST * TILE);      // [2][64][64] e4m3""",
  """  uint8_t* kring = smem;                                                 // [R_ST][2][64][64] e4m3, 64B-swizzled
  uint8_t* vland = kring + R_ST * KSTAGE;                                // [R_NVL][2][64][64] e4m3, 64B-swizzled
  uint8_t* vt = vland + R_NVL * KSTAGE;                                  // [R_NVT][2][72][64] e4m3 V^T + ones rows
  int* idxr = reinterpret_cast<int*>(vt + R_NVT * VTS);                  // [2*R_ST][TILE]: entry 4*ftk + k = token ftk + 16k
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * R_ST * TILE);      // [2][64][64] e4m3"""),
 ("""  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);         // full[Q_ST], empty[Q_ST], rx
  int* s_flag = reinterpret_cast<int*>(bars + 2 * Q_ST + 1);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * Q_ST + 2);       // [8] cache rows of the new tokens""",
  """  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);         // kfull, kempty [R_ST], vlfree [R_NVL], vtfull, vtempty [R_NVT], rx
  constexpr int NBAR = 2 * R_ST + R_NVL + 2 * R_NVT + 1;
  int* s_flag = reinterpret_cast<int*>(bars + NBAR);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + NBAR + 1);           // [8] cache rows of the new tokens"""),
 ("""  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + Q_ST);
  const uint32_t rxbar = smem_u32(bars + 2 * Q_ST);""",
  """  const uint32_t kfull0 = smem_u32(bars), kempty0 = kfull0 + 8 * R_ST, vlfree0 = kempty0 + 8 * R_ST;
  const uint32_t vtfull0 = vlfree0 + 8 * R_NVL, vtempty0 = vtfull0 + 8 * R_NVT, rxbar = vtempty0 + 8 * R_NVT;"""),
 ("""    for (int i = 0; i < Q_ST; i++) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, 2); }""",
  """    for (int i = 0; i < R_ST; i++) { mbar_init(kfull0 + 8 * i, 1); mbar_init(kempty0 + 8 * i, 8); }
    for (int i = 0; i < R_NVL; i++) mbar_init(vlfree0 + 8 * i, 4);
    for (int i = 0; i < R_NVT; i++) { mbar_init(vtfull0 + 8 * i, 4); mbar_init(vtempty0 + 8 * i, 8); }"""),
 ("const uint32_t kst = kring_u + (tl % Q_ST) * KSTAGE, vst = vland_u + (tl % Q_ST) * KSTAGE;", "const uint32_t kst = kring_u + (tl % R_ST) * KSTAGE, vst = vland_u + (tl % R_NVL) * KSTAGE;"),
 ("for (int tl = 0; tl < 2 * Q_PD; tl++) issue_idx(tl);", "for (int tl = 0; tl < 2 * R_PD; tl++) issue_idx(tl);"),
 ("for (int tl = 0; tl < Q_PD; tl++) { issue_gather(tl, false); cp_commit(); }", "for (int tl = 0; tl < R_PD; tl++) { issue_gather(tl, false); cp_commit(); }"),
 ("""  named_bar(1, QN);    // the q staging (overlapping the V^T buffers) is consumed
  for (int k = tid; k < 4 * 32; k += QN)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vt + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);""",
  """  named_bar(1, RN);    // the q staging (overlapping the V^T ring) is consumed
  for (int k = tid; k < R_NVT * 2 * 32; k += RN)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vt + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);"""),
]
for a, b in R:
    assert pro.count(a) == 1, a[:80]
    pro = pro.replace(a, b)
pro = pro.replace("(tl % (2 * Q_ST))", "(tl % (2 * R_ST))")
pro = pro.replace("QN", "RN")
assert "Q_" not in pro, [l for l in pro.split("\n") if "Q_" in l]
roles = open("scratch/attn8r_roles.cu").read()
merge = merge.replace("QN", "RN")
head = """// q_len 8, long full-attention ranges, both heads per CTA: warpgroup 0 gathers full K/V rows, warpgroup 1
// writes V^T tiles, warpgroups 2..5 take one KV head each (2 + hh, 4 + hh), the two pairs alternate tiles: two
// consumer warps per SMSP exp at any time while the other pair waits on its wgmmas.
constexpr int RN = 6 * 128, R_ST = 8, R_NVL = 8, R_NVT = 4, R_PD = 6;
"""
hs = q.index("// One merged output row"); he = q.index("constexpr int QN")
open("scratch/attn8r.cu", "w").write(q[hs:he] + head + pro + roles + merge)
print("ok")
