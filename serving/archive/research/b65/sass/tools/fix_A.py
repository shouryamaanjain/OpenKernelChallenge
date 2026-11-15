# A: the 16 post-norm weights of this lane in registers for the whole combine (were 4 LDS.128 per pass per route,
# 16-way bank conflicted: lane stride 64 B)
rep('''  const float* pw = S.postw + f;
''','''  // this lane's 16 post-norm weights, in registers for the whole combine: read from shared memory per route and
  // per pass they were 4 LDS.128 each, 16-way bank conflicted (lane stride 64 B)
  float pw[16];
#pragma unroll
  for (int q = 0; q < 16; q += 4) {
    const float4 v = *reinterpret_cast<const float4*>(S.postw + f + q);
    pw[q] = v.x;
    pw[q + 1] = v.y;
    pw[q + 2] = v.z;
    pw[q + 3] = v.w;
  }
''')
