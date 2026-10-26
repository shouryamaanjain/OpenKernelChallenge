DEVI void wgmma_ss_n64h(uint32_t (&d)[16], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},"
    "%16, %17, p, 1, 1;\n}\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
    : "l"(da), "l"(db), "r"(scale_d));
}
DEVI void fence_u16(uint32_t (&r)[16]) {
  asm volatile("" : "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3]), "+r"(r[4]), "+r"(r[5]), "+r"(r[6]), "+r"(r[7]),
                    "+r"(r[8]), "+r"(r[9]), "+r"(r[10]), "+r"(r[11]), "+r"(r[12]), "+r"(r[13]), "+r"(r[14]), "+r"(r[15]) :: "memory");
}
DEVI uint32_t hmax2u(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
// Softmax numerators of one head's 64 x 64 tile from f16 S (sh[2j + r]: row g + 8r, keys 8j + 2t, +1): row max in
// f16x2, reference R (eighths of a log2 unit, integer-valued float, never decreasing), P' = 2^(S cs - R / 8 + 8) as
// e4m3 bytes: t = S (8 cs) + (1656 - R) in f16 rounds to an integer in [1536, 1656]; its low byte = e4m3 bits.
DEVI void softmax_h(const uint32_t (&sh)[16], float (&R)[2], float cs8, uint32_t a8, uint32_t (&pp)[2][4], float (&alpha)[2]) {
  uint32_t a0 = hmax2u(sh[0], sh[2]), a1 = hmax2u(sh[4], sh[6]), a2 = hmax2u(sh[8], sh[10]), a3 = hmax2u(sh[12], sh[14]);
  uint32_t b0 = hmax2u(sh[1], sh[3]), b1 = hmax2u(sh[5], sh[7]), b2 = hmax2u(sh[9], sh[11]), b3 = hmax2u(sh[13], sh[15]);
  a0 = hmax2u(hmax2u(a0, a1), hmax2u(a2, a3));
  b0 = hmax2u(hmax2u(b0, b1), hmax2u(b2, b3));
  uint32_t mm = hmax2u(__byte_perm(a0, b0, 0x5410), __byte_perm(a0, b0, 0x7632));
  mm = hmax2u(mm, __shfl_xor_sync(0xffffffffu, mm, 1));
  mm = hmax2u(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
  const float2 mf = __half22float2(*reinterpret_cast<const __half2*>(&mm));
  const float rn0 = fmaxf(R[0], ceilf(cs8 * mf.x)), rn1 = fmaxf(R[1], ceilf(cs8 * mf.y));
  alpha[0] = (rn0 == R[0]) ? 1.f : ex2((R[0] - rn0) * 0.125f);
  alpha[1] = (rn1 == R[1]) ? 1.f : ex2((R[1] - rn1) * 0.125f);
  R[0] = rn0; R[1] = rn1;
  const uint32_t c0 = f16x2(1656.f - rn0, 1656.f - rn0), c1 = f16x2(1656.f - rn1, 1656.f - rn1);
  uint32_t t[16];
  #pragma unroll
  for (int j = 0; j < 8; j++) {
    t[2 * j] = hmax2u(hfma2u(sh[2 * j], a8, c0), 0x66006600u);
    t[2 * j + 1] = hmax2u(hfma2u(sh[2 * j + 1], a8, c1), 0x66006600u);
  }
  #pragma unroll
  for (int kk = 0; kk < 2; kk++) {
    pp[kk][0] = __byte_perm(t[8 * kk], t[8 * kk + 2], 0x6420);
    pp[kk][1] = __byte_perm(t[8 * kk + 1], t[8 * kk + 3], 0x6420);
    pp[kk][2] = __byte_perm(t[8 * kk + 4], t[8 * kk + 6], 0x6420);
    pp[kk][3] = __byte_perm(t[8 * kk + 5], t[8 * kk + 7], 0x6420);
  }
}
