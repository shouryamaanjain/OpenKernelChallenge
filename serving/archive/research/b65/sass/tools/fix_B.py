# B: staging layout [route][half][32 lanes] (uint4): LDS.128 / cp.async with a 16 B lane stride, conflict-free
# (was [route][32 lanes][2]: 32 B lane stride, 2-way conflicted)
rep('''// Requests this thread's slice of each route's z into stage ([route][32 lanes][2]); the caller commits the''',
    '''// Requests this thread's slice of each route's z into stage ([route][2][32 lanes]); the caller commits the''')
rep('''    cp_async16(smem_u32(stage + (r * 32 + lane) * 2), z);
    cp_async16(smem_u32(stage + (r * 32 + lane) * 2 + 1), z + 1);''',
    '''    cp_async16(smem_u32(stage + r * 64 + lane), z);
    cp_async16(smem_u32(stage + r * 64 + 32 + lane), z + 1);''')
rep('''      uint4 z0 = stage[(r * 32 + lane) * 2], z1 = stage[(r * 32 + lane) * 2 + 1];''',
    '''      uint4 z0 = stage[r * 64 + lane], z1 = stage[r * 64 + 32 + lane];''')
rep('''        stage[(r * 32 + lane) * 2] = z0;
        stage[(r * 32 + lane) * 2 + 1] = z1;''','''        stage[r * 64 + lane] = z0;
        stage[r * 64 + 32 + lane] = z1;''')
rep('''      const uint4 z[2] = {stage[(r * 32 + lane) * 2], stage[(r * 32 + lane) * 2 + 1]};''',
    '''      const uint4 z[2] = {stage[r * 64 + lane], stage[r * 64 + 32 + lane]};''')
rep('''  constexpr int STAGE_U4 = NCW * TOPK * 64;  // uint4 of one staging buffer: [warp][route][32 lanes][2]''',
    '''  constexpr int STAGE_U4 = NCW * TOPK * 64;  // uint4 of one staging buffer: [warp][route][2][32 lanes]''')
