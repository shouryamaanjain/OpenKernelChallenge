# v535 = v533 + SPEC (template bool on attn8q / attn8bq, host bit 51, with PIPE): speculative softmax. P' is computed at once with
# the current reference R; a per-thread max (no shuffles) and ONE warp vote check whether any score exceeds R by > 0.5 log2
# (P' <= 2^8.5 < 448, so e4m3 never saturates); only then (rare: early tiles) the full softmax_h runs (max shuffles, R update, alpha).
src = open('/home/ubuntu/okc-work/muse_attention_decode/sub_v533.py').read()
anchor = "// MN-major, 128B swizzle (16 B chunk ^= row & 7), 8-row groups 1024 B apart (B operand of f16 P.V).\n"
assert src.count(anchor) == 1
spec = r'''// speculative softmax_h: P' with the current reference R when no score of the warp exceeds R by more than half a log2 unit
// (then alpha = 1, R unchanged); otherwise the full softmax_h (row max over the quad, R update, alpha)
DEVI void softmax_h_spec(const uint32_t (&sh)[16], float (&R)[2], float cs8, float ics8, uint32_t a8, uint32_t (&pp)[2][4], float (&alpha)[2]) {
  uint32_t a0 = hmax2u(sh[0], sh[2]), a1 = hmax2u(sh[4], sh[6]), a2 = hmax2u(sh[8], sh[10]), a3 = hmax2u(sh[12], sh[14]);
  uint32_t b0 = hmax2u(sh[1], sh[3]), b1 = hmax2u(sh[5], sh[7]), b2 = hmax2u(sh[9], sh[11]), b3 = hmax2u(sh[13], sh[15]);
  a0 = hmax2u(hmax2u(a0, a1), hmax2u(a2, a3));
  b0 = hmax2u(hmax2u(b0, b1), hmax2u(b2, b3));
  const uint32_t mm = hmax2u(__byte_perm(a0, b0, 0x5410), __byte_perm(a0, b0, 0x7632));   // this thread's (row g, row g + 8) max
  const uint32_t th = f16x2((R[0] + 4.f) * ics8, (R[1] + 4.f) * ics8);                   // S cs8 <= R + 4 (eighths)
  uint32_t gt;
  asm("set.gt.u32.f16x2 %0, %1, %2;\n" : "=r"(gt) : "r"(mm), "r"(th));
  if (__any_sync(0xffffffffu, gt != 0u)) { softmax_h(sh, R, cs8, a8, pp, alpha); return; }
  alpha[0] = 1.f; alpha[1] = 1.f;
  const uint32_t c0 = f16x2(1720.f - R[0], 1720.f - R[0]), c1 = f16x2(1720.f - R[1], 1720.f - R[1]);
  uint32_t t[16];
  #pragma unroll
  for (int j = 0; j < 8; j++) {
    t[2 * j] = hmax2u(hfma2u(sh[2 * j], a8, c0), 0x66006600u) * 128u + 0xffcd0000u;
    t[2 * j + 1] = hmax2u(hfma2u(sh[2 * j + 1], a8, c1), 0x66006600u) * 128u + 0xffcd0000u;
  }
  #pragma unroll
  for (int kk = 0; kk < 2; kk++) {
    pp[kk][0] = cvt_e4m3x4_f16x2(t[8 * kk], t[8 * kk + 2]);
    pp[kk][1] = cvt_e4m3x4_f16x2(t[8 * kk + 1], t[8 * kk + 3]);
    pp[kk][2] = cvt_e4m3x4_f16x2(t[8 * kk + 4], t[8 * kk + 6]);
    pp[kk][3] = cvt_e4m3x4_f16x2(t[8 * kk + 5], t[8 * kk + 7]);
  }
}
'''
src = src.replace(anchor, spec + anchor)
# templates
for old, new in (("template <int CREG, int CC = 0, int E2 = 0, int RC = 0, int QPDT = QPD, bool PIPE = false>",
                  "template <int CREG, int CC = 0, int E2 = 0, int RC = 0, int QPDT = QPD, bool PIPE = false, bool SPEC = false>"),
                 ("template <int CREG, bool E2B = false, int QPDT = QPD, bool PIPE = false>",
                  "template <int CREG, bool E2B = false, int QPDT = QPD, bool PIPE = false, bool SPEC = false>")):
    assert src.count(old) == 1, old
    src = src.replace(old, new)
old = "softmax_h(sh, R, cs8, a8, pr, alpha);   // PIPE: pr's earlier reads by P.V(it - 2) are scoreboard-protected"
assert src.count(old) == 2, src.count(old)
src = src.replace(old, "if constexpr (SPEC) softmax_h_spec(sh, R, cs8, 1.f / cs8, a8, pr, alpha); else softmax_h(sh, R, cs8, a8, pr, alpha);")
# host: SPEC instances under bit 51 (with PIPE)
oq = "(((pt_prefetch >> 52) & 1) ? attn8q_kernel<104, 0, 0, 0, QPD, true> : attn8q_kernel<104>)"
assert src.count(oq) == 1
src = src.replace(oq, "(((pt_prefetch >> 52) & 1) ? (((pt_prefetch >> 51) & 1) ? attn8q_kernel<104, 0, 0, 0, QPD, true, true> : attn8q_kernel<104, 0, 0, 0, QPD, true>) : attn8q_kernel<104>)")
ob = "(((pt_prefetch >> 52) & 1) ? attn8bq_kernel<104, false, QPD, true> : attn8bq_kernel<104>)"
assert src.count(ob) == 1
src = src.replace(ob, "(((pt_prefetch >> 52) & 1) ? (((pt_prefetch >> 51) & 1) ? attn8bq_kernel<104, false, QPD, true, true> : attn8bq_kernel<104, false, QPD, true>) : attn8bq_kernel<104>)")
f_old = "Q_PIPE_BATCHES = (16, 32)\n"
assert src.count(f_old) == 1
src = src.replace(f_old, f_old + "Q_SPEC = True            # ... with the speculative softmax (P' at the current reference, one overflow vote; bit 51)\n")
k_old = "                  | ((1 << 52) if (Q_PIPE and ATTN8Q and length == 8 and not cfg[\"window\"] and batch in Q_PIPE_BATCHES and batch in SPLITPROD_BATCHES) else 0)\n"
assert src.count(k_old) == 1
src = src.replace(k_old, k_old + "                  | ((1 << 51) if (Q_SPEC and Q_PIPE and ATTN8Q and length == 8 and not cfg[\"window\"] and batch in Q_PIPE_BATCHES and batch in SPLITPROD_BATCHES) else 0)\n")
assert src.count('"muse_attn_v533"') == 1
src = src.replace('"muse_attn_v533"', '"muse_attn_v535"')
open('/home/ubuntu/okc-work/muse_attention_decode/sub_v535.py', 'w').write(src)
print("sub_v535.py", len(src.encode()))
