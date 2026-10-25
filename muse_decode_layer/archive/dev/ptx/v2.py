OLD = '''    uint32_t A0[4][4], A1[4][4];
    const uint32_t sbase = smem_u32(smem);
    auto step = [&](uint32_t (&A)[4][4], int q) {
        const int slot = s_tot % LS;
        mbar_wait(smem_u32(&full[slot]), (s_tot / LS) & 1);
        const uint32_t sb = sbase + slot * L_STG;
        wg_decode_quad(sb + (wgi * 4 + w) * QB, lane, A);
        const uint64_t d0 = make_desc(sb + L_WB);
        // pin all A fragments (and the accumulators) before the wgmma batch, so ptxas does not interleave
        // the decode with the async wgmmas (which forces a wait after every wgmma)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int i = 0; i < 4; i++) asm volatile("" : "+r"(A[j][i]) :: "memory");
        #pragma unroll
        for (int i = 0; i < N / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
        wg_fence();
        #pragma unroll
        for (int j = 0; j < 4; j++) wgmma_dispatch<N>(acc, A[j][0], A[j][1], A[j][2], A[j][3], d0 + 2 * j);
        wg_commit();
        #pragma unroll
        for (int i = 0; i < N / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
        wg_wait<1>();
        // the previous stage's wgmmas (all 4 warps of this warpgroup) are done: release it
        if (q > 0 && w == 0 && lane == 0) mbar_arrive_cta(smem_u32(&empty[(s_tot - 1) % LS]));
        ++s_tot;
    };
    #pragma unroll 1
    for (int q = 0; q < 64; q += 2) {
        step(A0, q);
        step(A1, q + 1);
    }'''
NEW = '''    uint32_t A[2][4][4];
    const uint32_t sbase = smem_u32(smem);
    #pragma unroll 1
    for (int q = 0; q < 64; q += 2) {
        #pragma unroll
        for (int qq = 0; qq < 2; qq++) {
            const int slot = s_tot % LS;
            mbar_wait(smem_u32(&full[slot]), (s_tot / LS) & 1);
            const uint32_t sb = sbase + slot * L_STG;
            wg_decode_quad(sb + (wgi * 4 + w) * QB, lane, A[qq]);
            const uint64_t d0 = make_desc(sb + L_WB);
            wg_fence();
            #pragma unroll
            for (int j = 0; j < 4; j++) wgmma_dispatch<N>(acc, A[qq][j][0], A[qq][j][1], A[qq][j][2], A[qq][j][3], d0 + 2 * j);
            wg_commit();
            wg_wait<1>();
            if ((q + qq) > 0 && w == 0 && lane == 0) mbar_arrive_cta(smem_u32(&empty[(s_tot - 1) % LS]));
            ++s_tot;
        }
    }'''
def arr(c):
    assert OLD in c
    return c.replace(OLD, NEW)
def arr_noarrive(c):
    c = arr(c)
    return c.replace("            if ((q + qq) > 0 && w == 0 && lane == 0) mbar_arrive_cta(smem_u32(&empty[(s_tot - 1) % LS]));\n", "")
def arr_noepi(c):
    c = arr(c)
    i = c.index("    const float g = gs[e];\n    const int q4 = lane & 3, r = lane >> 2;\n    const int slab = block * 16 + wgi * 4 + w;\n    if (UP) {\n        __nv_bfloat16* o")
    j = c.index("\ntemplate <bool UP>\n__global__ void __launch_bounds__(544, 1)\nmoeL_kernel(")
    return c[:i] + "    if (acc[0] == 1.2345f) ((float*)out)[0] = acc[1];\n}\n" + c[j:]
variants = {"arr": arr, "arr_noarrive": arr_noarrive, "arr_noepi": arr_noepi}
