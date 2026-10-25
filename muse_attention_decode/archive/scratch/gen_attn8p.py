# Build scratch/attn8p.cu from scratch/attn8q.cu (prologue, gather helpers, merge) plus the attn8p roles.
q = open("scratch/attn8q.cu").read()
kstart = q.index("__global__ void __launch_bounds__(QN, 1) attn8q_kernel")
split = q.index("  if (wg == 0) {\n    asm volatile(\"setmaxnreg.dec.sync.aligned.u32 24;")
mstart = q.index("  // ---- 5. merge this CTA's rows")
pro = q[kstart:split]
merge = q[mstart:]
R = [
 ("__global__ void __launch_bounds__(QN, 1) attn8q_kernel(Params p, int chunk) {", "__global__ void __launch_bounds__(PN, 1) attn8p_kernel(Params p, int chunk) {"),
 ("""  uint8_t* kring = smem;                                                 // [Q_ST][2][64][64] e4m3, 64B-swizzled
  uint8_t* vland = kring + Q_ST * KSTAGE;                                // [Q_ST][2][64][64] e4m3, 64B-swizzled
  uint8_t* vt = vland + Q_ST * KSTAGE;                                   // [4][72][64] e4m3 V^T + ones rows, one per consumer
  int* idxr = reinterpret_cast<int*>(vt + 4 * VT_BYTES);                 // [2*Q_ST][TILE]: entry 4*ftk + k = token ftk + 16k
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * Q_ST * TILE);      // [2][64][64] e4m3""",
  """  uint8_t* kring = smem;                                                 // [P_ST][2][64][64] e4m3, 64B-swizzled
  uint8_t* vland = kring + P_ST * KSTAGE;                                // [P_NVL][2][64][64] e4m3, 64B-swizzled
  uint8_t* vt = vland + P_NVL * KSTAGE;                                  // [P_NVT][2][72][64] e4m3 V^T + ones rows
  int* idxr = reinterpret_cast<int*>(vt + P_NVT * VTS);                  // [2*P_ST][TILE]: entry 4*ftk + k = token ftk + 16k
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * P_ST * TILE);      // [2][64][64] e4m3"""),
 ("""  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);         // full[Q_ST], empty[Q_ST], rx
  int* s_flag = reinterpret_cast<int*>(bars + 2 * Q_ST + 1);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * Q_ST + 2);       // [8] cache rows of the new tokens""",
  """  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);         // kfull, kempty [P_ST], vlfree [P_NVL], vtfull, vtempty [P_NVT], rx
  constexpr int NBAR = 2 * P_ST + P_NVL + 2 * P_NVT + 1;
  int* s_flag = reinterpret_cast<int*>(bars + NBAR);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + NBAR + 1);           // [8] cache rows of the new tokens"""),
 ("""  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + Q_ST);
  const uint32_t rxbar = smem_u32(bars + 2 * Q_ST);""",
  """  const uint32_t kfull0 = smem_u32(bars), kempty0 = kfull0 + 8 * P_ST, vlfree0 = kempty0 + 8 * P_ST;
  const uint32_t vtfull0 = vlfree0 + 8 * P_NVL, vtempty0 = vtfull0 + 8 * P_NVT, rxbar = vtempty0 + 8 * P_NVT;"""),
 ("""    for (int i = 0; i < Q_ST; i++) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, 2); }""",
  """    for (int i = 0; i < P_ST; i++) { mbar_init(kfull0 + 8 * i, 1); mbar_init(kempty0 + 8 * i, 8); }
    for (int i = 0; i < P_NVL; i++) mbar_init(vlfree0 + 8 * i, 4);
    for (int i = 0; i < P_NVT; i++) { mbar_init(vtfull0 + 8 * i, 4); mbar_init(vtempty0 + 8 * i, 8); }"""),
 ("const uint32_t kst = kring_u + (tl % Q_ST) * KSTAGE, vst = vland_u + (tl % Q_ST) * KSTAGE;", "const uint32_t kst = kring_u + (tl % P_ST) * KSTAGE, vst = vland_u + (tl % P_NVL) * KSTAGE;"),
 ("for (int tl = 0; tl < 2 * Q_PD; tl++) issue_idx(tl);", "for (int tl = 0; tl < 2 * P_PD; tl++) issue_idx(tl);"),
 ("for (int tl = 0; tl < Q_PD; tl++) { issue_gather(tl, false); cp_commit(); }", "for (int tl = 0; tl < P_PD; tl++) { issue_gather(tl, false); cp_commit(); }"),
 ("""  named_bar(1, QN);    // the q staging (overlapping the V^T buffers) is consumed
  for (int k = tid; k < 4 * 32; k += QN)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vt + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);""",
  """  named_bar(1, PN);    // the q staging (overlapping the V^T ring) is consumed
  for (int k = tid; k < P_NVT * 2 * 32; k += PN)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vt + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);"""),
 ("""    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }""", """    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  ntiles += ntiles & 1;   // the consumers step two tiles per loop trip (a padding tile is zero-filled and masked)"""),
]
for a, b in R:
    assert pro.count(a) == 1, a[:80]
    pro = pro.replace(a, b)
pro = pro.replace("(tl % (2 * Q_ST))", "(tl % (2 * P_ST))")
pro = pro.replace("QN", "PN")
assert "Q_" not in pro, [l for l in pro.split("\n") if "Q_" in l]
roles = open("scratch/attn8p_roles.cu").read()
merge = merge.replace("QN", "PN")
head = """// q_len 8, long full-attention ranges, both heads per CTA: warpgroup 0 gathers full K/V rows, warpgroup 1
// writes V^T tiles, warpgroups 2 and 3 take one KV head each of every tile (Q.K^T of the next tile and
// P.V of the previous one overlap each softmax).
constexpr int PN = 4 * 128, P_ST = 8, P_NVL = 8, P_NVT = 4, P_PD = 6;
DEVI void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory"); }
"""
open("scratch/attn8p.cu", "w").write(head + pro + roles + merge)
print("ok")
