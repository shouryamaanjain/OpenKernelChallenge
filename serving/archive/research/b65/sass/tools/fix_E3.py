# E3: stage_token's request loop unrolled over the TOPK routes: the row shuffles issue back to back
rep('''#pragma unroll 1
  for (unsigned m = okm; m; m &= m - 1) {
    const int r = __ffs(m) - 1;
    const uint4* z = route_z(zbase, row, r);''','''#pragma unroll
  for (int r = 0; r < TOPK; r++) {
    const uint4* z = route_z(zbase, row, r);
    if (!(okm >> r & 1)) continue;''')
