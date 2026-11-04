// moeprep_xp (DRAFT, T > 16, XPREP mode): routing CTAs first (blockIdx < R), then T norm CTAs.
//  routing: one warp per token, top-8 of sigmoid(0.177 * logits) + bias (bit-identical to moeprep), ids / wts out;
//           each routing CTA arrives on ctr[0]; the LAST one runs okc_route_image (moe session) and release-stores ctr[2] = 1.
//  norm:    rmsnorm(p row) * gain -> bf16 row in smem; spin (acquire) on ctr[2]; for every LOCAL route of the token,
//           512 uint4 stores into xA (job j, row r) in KPERM3 order; arrive on ctr[1]; the last norm CTA resets ctr[0..2].
// image accessors (placeholders until the moe session's part 2): img_pos(i), img_nj(), img_jS(j), img_jC(j), img_jrow(j)
__device__ __forceinline__ int kperm3_B(int G) { return 8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1); }
// CONTRACT (moe session, 07:25): image = okc::Smem byte image (XMOE defines) + unsigned char jof[EMAX] at
//   img + roundup(sizeof(okc::Smem), 128). okc_route_image needs topk_ids, M (E = 8M), lo, nloc; 512 threads (NW 16);
//   no global side effects. Lookup: i = 8t+s; q = pos[i] (short, -1 non-local); j = jof[q]; r = q - jS[j];
//   npad = 8*ceil(jC[j]/8); ntt = npad/8; job base (bf16) = jrow[j]*4096 in xA (= p.xA, scratch[2] + EMAX*HD).
//   xA uint4 index within the job: ((st*ntt + (r>>3))*32 + G)*8 + (r&7); uint4 = bf16 pairs at stage-local k = 2B(G)+64t.
//   XMOE_pre waits on PDL only (no xready). Must keep moeprep's side effects: zero p rows (clear & 1) and logits after use,
//   L2-discard hdead rows; ids / wts still written (lfin uses them).
