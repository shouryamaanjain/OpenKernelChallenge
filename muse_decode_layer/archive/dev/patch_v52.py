"""sub_v52 = sub_v51 with a 10th warp in wgemmc / wgemm that zeroes the later kernels' accumulators and (wgemmc) applies
the escape corrections while the consumer warpgroups run the main loop (H100 standalone: the escape loop in front of
the k-loop cost 1-3 us per compressed GEMV, more at T = 32)."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v51.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v52.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


# wgemm (SS): zeroing on warp 9
rep("""template <int TN, int S>
__global__ void __launch_bounds__(288, 1)
wgemm_kernel(""", """template <int TN, int S>
__global__ void __launch_bounds__(320, 1)
wgemm_kernel(""")
rep("""    PDL_WAIT();
    for (int i = blockIdx.x * 256 + tid; i < zn4; i += gridDim.x * 256) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];""", """    if (warp == 9) {  // side warp: zero the later kernels' accumulators
        PDL_WAIT();
        for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }
    PDL_WAIT();
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];""")
# wgemmc: zeroing + escapes on warp 9
rep("""template <int TN, int S>
__global__ void __launch_bounds__(288, 1)
wgemmc_kernel(""", """template <int TN, int S>
__global__ void __launch_bounds__(320, 1)
wgemmc_kernel(""")
rep("""    const int e0 = esc_off[u0], e1 = esc_off[u1];
    PDL_WAIT();
    for (int i = blockIdx.x * 256 + tid; i < zn4; i += gridDim.x * 256) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    // escapes of this CTA's tiles: out[t][row] += (w - v) x[t][k] (v = the decoded stand-in), exact products
    for (int e = e0 + tid; e < e1; e += 256) {""", """    if (warp == 9) {
    // side warp, concurrent with the k-loop: zero the later kernels' accumulators, then the escapes of this CTA's
    // tiles: out[t][row] += (w - v) x[t][k] (v = the decoded stand-in), exact products
    const int e0 = esc_off[u0], e1 = esc_off[u1];
    PDL_WAIT();
    for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int e = e0 + lane; e < e1; e += 32) {""")
# close the side-warp block after the escape loop: find the end of the escape loop (the line before 'const int wg = ...' in wgemmc)
old = """            for (int t = 0; t < T; t++) red_add(o + (size_t)t * ld + r2, dv * __bfloat162float(x[(size_t)t * K + k]));
        }
    }
    const int wg = warp >> 2, wi = warp & 3;"""
if s.count(old) == 1:
    s = s.replace(old, """            for (int t = 0; t < T; t++) red_add(o + (size_t)t * ld + r2, dv * __bfloat162float(x[(size_t)t * K + k]));
        }
    }
    return;
    }
    PDL_WAIT();
    const int wg = warp >> 2, wi = warp & 3;""")
else:
    old2 = """            if (t < T) red_add(o + (size_t)t * ld + r2, dv * xv[t]);
    }
    const int wg = warp >> 2, wi = warp & 3;"""
    assert s.count(old2) == 1, "escape loop end not found"
    s = s.replace(old2, """            if (t < T) red_add(o + (size_t)t * ld + r2, dv * xv[t]);
    }
    return;
    }
    PDL_WAIT();
    const int wg = warp >> 2, wi = warp & 3;""")
rep("""    launch_pdl(k, dim3(132), dim3(288), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew);""",
    """    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew);""")
rep("""    launch_pdl(k, dim3(132), dim3(288), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x);""",
    """    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x);""")
for a, b in (('"muse_layer_v51"', '"muse_layer_v52"'), ('"muse_layer_v51_attn"', '"muse_layer_v52_attn"'),
             ('"muse_layer_v51_moe"', '"muse_layer_v52_moe"')):
    rep(a, b)
open(OUT, "w").write(s)
print("wrote", OUT)
