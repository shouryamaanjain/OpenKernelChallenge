# C (needs A, B): the first route's 16 products z * postw stay in registers from the sums-of-squares pass to the
# weighted sum (same FMULs, same FFMA order: o += cf * product); later routes reload and recompute as before
rep('''    float* cred = S.cred[it & 1][warp];
#pragma unroll 1
    for (unsigned m = okm; m; m &= m - 1) {
      const int r = __ffs(m) - 1;
      uint4 z0 = stage[r * 64 + lane], z1 = stage[r * 64 + 32 + lane];''','''    float* cred = S.cred[it & 1][warp];
    // one route's sum of squares (products z * postw into pr, as the weighted sum forms them)
    auto sumsq = [&](int r, float(&pr)[16]) {
      uint4 z0 = stage[r * 64 + lane], z1 = stage[r * 64 + 32 + lane];''')
rep('''      const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(&z0);
      float s = 0.f;
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float2 a = __bfloat1622float2(zz[q]);
        const float ax = a.x * pw[2 * q], ay = a.y * pw[2 * q + 1];
        s += ax * ax + ay * ay;
      }
      zz = reinterpret_cast<const __nv_bfloat162*>(&z1);
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float2 a = __bfloat1622float2(zz[q]);
        const float ax = a.x * pw[8 + 2 * q], ay = a.y * pw[9 + 2 * q];
        s += ax * ax + ay * ay;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        s += __shfl_xor_sync(FULL, s, o);
      if (lane == 0) cred[r] = s;
    }''','''      const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(&z0);
      float s = 0.f;
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float2 a = __bfloat1622float2(zz[q]);
        pr[2 * q] = a.x * pw[2 * q];
        pr[2 * q + 1] = a.y * pw[2 * q + 1];
        const float ax = pr[2 * q], ay = pr[2 * q + 1];
        s += ax * ax + ay * ay;
      }
      zz = reinterpret_cast<const __nv_bfloat162*>(&z1);
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float2 a = __bfloat1622float2(zz[q]);
        pr[8 + 2 * q] = a.x * pw[8 + 2 * q];
        pr[9 + 2 * q] = a.y * pw[9 + 2 * q];
        const float ax = pr[8 + 2 * q], ay = pr[9 + 2 * q];
        s += ax * ax + ay * ay;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        s += __shfl_xor_sync(FULL, s, o);
      if (lane == 0) cred[r] = s;
    };
    float p0[16];  // the first route's products, kept for the weighted sum
    {
      unsigned m = okm;
      if (m) {
        sumsq(__ffs(m) - 1, p0);
        m &= m - 1;
      }
#pragma unroll 1
      for (; m; m &= m - 1) {
        float pr[16];
        sumsq(__ffs(m) - 1, pr);
      }
    }''')
rep('''#pragma unroll 1
    for (unsigned m = okm; m; m &= m - 1) {
      const int r = __ffs(m) - 1;
      const float cf = __shfl_sync(FULL, coef, r);
      const uint4 z[2] = {stage[r * 64 + lane], stage[r * 64 + 32 + lane]};''','''    unsigned m2 = okm;
    if (m2) {  // the first route: its products kept from the sums-of-squares pass (same FFMA: o = cf * p + o)
      const float cf = __shfl_sync(FULL, coef, __ffs(m2) - 1);
#pragma unroll
      for (int q = 0; q < 16; q++)
        o[q] += cf * p0[q];
      m2 &= m2 - 1;
    }
#pragma unroll 1
    for (unsigned m = m2; m; m &= m - 1) {
      const int r = __ffs(m) - 1;
      const float cf = __shfl_sync(FULL, coef, r);
      const uint4 z[2] = {stage[r * 64 + lane], stage[r * 64 + 32 + lane]};''')
