"""sub_v28 = sub_v27 + (1) no memset node at the start: the qkv split-K accumulator and the attention counters live in
a persistent zeroed buffer that the last boundary kernel re-zeroes for the next call; (2) PDL fp32->bf16 qkv convert."""
import sys
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v27.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v28.py"
s = open(SRC).read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


for a in ("muse_layer_v27", ):
    s = s.replace(f'"{a}"', '"muse_layer_v28"').replace(f'"{a}_attn"', '"muse_layer_v28_attn"').replace(f'"{a}_moe"', '"muse_layer_v28_moe"')
ZERO = "    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < zn4; i += gridDim.x * blockDim.x) zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);\n"
# boundary2
sub1("""                                 float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out) {
    PDL_WAIT(); PDL_TRIGGER();
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int i0 = threadIdx.x * 8;
    float fv[8], sv[8];""", """                                 float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, float4* __restrict__ zp, int zn4) {
    PDL_WAIT(); PDL_TRIGGER();
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int i0 = threadIdx.x * 8;
    float fv[8], sv[8];""")
sub1("""    for (int k = 0; k < 4; k++) hv[k] = __floats2bfloat162_rn(sv[2 * k] * rs * gain_n[i0 + 2 * k], sv[2 * k + 1] * rs * gain_n[i0 + 2 * k + 1]);
    *(uint4*)(h_out + (size_t)t * 8192 + i0) = *(uint4*)hv;
}

// rms(p)*(1+w) over 4096 -> bf16.""", """    for (int k = 0; k < 4; k++) hv[k] = __floats2bfloat162_rn(sv[2 * k] * rs * gain_n[i0 + 2 * k], sv[2 * k + 1] * rs * gain_n[i0 + 2 * k + 1]);
    *(uint4*)(h_out + (size_t)t * 8192 + i0) = *(uint4*)hv;
""" + ZERO + """}

// rms(p)*(1+w) over 4096 -> bf16.""")
sub1("""void boundary2(torch::Tensor f, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gain_f,
               torch::Tensor gain_n, torch::Tensor s_out, torch::Tensor h_out) {
    int T = s.size(0);
    launch_pdl(boundary2_kernel, dim3(T), dim3(1024), 0, at::cuda::getCurrentCUDAStream(), 
        f.data_ptr<float>(), (int)f.size(1), s.data_ptr<float>(), alpha.data_ptr<float>(), beta.data_ptr<float>(),
        gain_f.data_ptr<float>(), gain_n.data_ptr<float>(), s_out.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr());
}""", """void boundary2(torch::Tensor f, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gain_f,
               torch::Tensor gain_n, torch::Tensor s_out, torch::Tensor h_out, torch::Tensor zb) {
    int T = s.size(0);
    launch_pdl(boundary2_kernel, dim3(T), dim3(1024), 0, at::cuda::getCurrentCUDAStream(), 
        f.data_ptr<float>(), (int)f.size(1), s.data_ptr<float>(), alpha.data_ptr<float>(), beta.data_ptr<float>(),
        gain_f.data_ptr<float>(), gain_n.data_ptr<float>(), s_out.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr(),
        (float4*)zb.data_ptr(), (int)(zb.numel() / 4));
}""")
sub1("""void boundary2(torch::Tensor f, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gain_f,
               torch::Tensor gain_n, torch::Tensor s_out, torch::Tensor h_out);""", """void boundary2(torch::Tensor f, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gain_f,
               torch::Tensor gain_n, torch::Tensor s_out, torch::Tensor h_out, torch::Tensor zb);""")
# boundary_mc
sub1("""        float* __restrict__ mom, unsigned int* __restrict__ counter, int T, float eps_b, float eps_s) {
    PDL_WAIT(); PDL_TRIGGER();""", """        float* __restrict__ mom, unsigned int* __restrict__ counter, int T, float eps_b, float eps_s, float4* __restrict__ zp, int zn4) {
    PDL_WAIT(); PDL_TRIGGER();""")
sub1("""        hv[0] = __floats2bfloat162_rn(o.x * rs * gn.x, o.y * rs * gn.y);
        hv[1] = __floats2bfloat162_rn(o.z * rs * gn.z, o.w * rs * gn.w);
        *(uint2*)(h_out + (size_t)t * 8192 + e) = *(uint2*)hv;
    }
}""", """        hv[0] = __floats2bfloat162_rn(o.x * rs * gn.x, o.y * rs * gn.y);
        hv[1] = __floats2bfloat162_rn(o.z * rs * gn.z, o.w * rs * gn.w);
        *(uint2*)(h_out + (size_t)t * 8192 + e) = *(uint2*)hv;
    }
""" + ZERO + """}""")
sub1("""                 torch::Tensor s_out, torch::Tensor h_out, torch::Tensor mom, double eps_b, double eps_s, int64_t use_gb) {
    int T = s.size(0);""", """                 torch::Tensor s_out, torch::Tensor h_out, torch::Tensor mom, double eps_b, double eps_s, int64_t use_gb, torch::Tensor zb) {
    int T = s.size(0);""")
sub1("""        (unsigned int*)(mom.data_ptr<float>() + T * 4), T, (float)eps_b, (float)eps_s);""",
     """        (unsigned int*)(mom.data_ptr<float>() + T * 4), T, (float)eps_b, (float)eps_s, (float4*)zb.data_ptr(), (int)(zb.numel() / 4));""")
sub1("""                 torch::Tensor s_out, torch::Tensor h_out, torch::Tensor mom, double eps_b, double eps_s, int64_t use_gb);""",
     """                 torch::Tensor s_out, torch::Tensor h_out, torch::Tensor mom, double eps_b, double eps_s, int64_t use_gb, torch::Tensor zb);""")
# PDL convert kernel
CVT = r'''
// fp32 -> bf16 (8 per thread), PDL-launched so its launch hides behind the producer.
__global__ void __launch_bounds__(256) cvt_bf16_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int n8) {
    PDL_WAIT(); PDL_TRIGGER();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n8) return;
    const float4 a = __ldcg((const float4*)in + 2 * i), b = __ldcg((const float4*)in + 2 * i + 1);
    __align__(16) __nv_bfloat162 h[4];
    h[0] = __floats2bfloat162_rn(a.x, a.y); h[1] = __floats2bfloat162_rn(a.z, a.w);
    h[2] = __floats2bfloat162_rn(b.x, b.y); h[3] = __floats2bfloat162_rn(b.z, b.w);
    *((uint4*)out + i) = *(uint4*)h;
}
void cvt_bf16(torch::Tensor in, torch::Tensor out) {
    const int n8 = (int)(in.numel() / 8);
    launch_pdl(cvt_bf16_kernel, dim3((n8 + 255) / 256), dim3(256), 0, at::cuda::getCurrentCUDAStream(), in.data_ptr<float>(),
        (__nv_bfloat16*)out.data_ptr(), n8);
}
'''
cuda_end = s.index('"""\n\nCPP_SRC = """')
s = s[:cuda_end] + CVT + s[cuda_end:]
sub1('CPP_SRC = """\n', 'CPP_SRC = """\nvoid cvt_bf16(torch::Tensor in, torch::Tensor out);\n')
sub1('"moeL", "moeprep"],', '"moeL", "moeprep", "cvt_bf16"],')
# prepare: persistent zeroed scratch (qkv accumulator + attention counters)
sub1('    st["mgrid"] = torch.cuda.get_device_properties(dev).multi_processor_count\n',
     '    st["mgrid"] = torch.cuda.get_device_properties(dev).multi_processor_count\n'
     '    # qkv split-K accumulator + attention counters: zero at rest; the last boundary kernel of a call re-zeroes it\n'
     '    st["ws0"] = torch.zeros(GEMV_MAX_T * QKV_N + 65536, device=dev, dtype=torch.float32)\n'
     '    st["nozb"] = torch.zeros(4, device=dev, dtype=torch.float32)\n')
# kernel_fn
sub1("""        ws0 = torch.zeros(T * QKV_N + nctr, device=dev, dtype=torch.float32)
        qkv = ws0[:T * QKV_N].view(T, QKV_N)""", """        nz = T * QKV_N + nctr
        nz += (-nz) % 4
        assert nz <= st["ws0"].numel()
        ws0 = st["ws0"][:nz]
        qkv = ws0[:T * QKV_N].view(T, QKV_N)""")
sub1("""        qkv_bf = qkv.to(torch.bfloat16)
    else:
        counter = torch.zeros(nctr, device=dev, dtype=torch.int32)""", """        qkv_bf = torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16)
        ext.cvt_bf16(qkv, qkv_bf)
    else:
        nz = nctr + (-nctr) % 4
        assert nz <= st["ws0"].numel()
        ws0 = st["ws0"][:nz]
        counter = ws0[:nctr].view(torch.int32)""")
sub1("""        ext.boundary_mc(a, a, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, mom1, 1e-8, 1e-5, 0)""",
     """        ext.boundary_mc(a, a, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, mom1, 1e-8, 1e-5, 0, st["nozb"][:0])""")
sub1("""        ext.boundary_mc(f, st["g_postffn"], s1, st["a2"], st["b2"], st["g_next"], s2, hid, mom2, 1e-8, 1e-5, 1)
    else:
        ext.boundary2(f, s1, st["a2"], st["b2"], st["g_postffn"], st["g_next"], s2, hid)""",
     """        ext.boundary_mc(f, st["g_postffn"], s1, st["a2"], st["b2"], st["g_next"], s2, hid, mom2, 1e-8, 1e-5, 1, ws0)
    else:
        ext.boundary2(f, s1, st["a2"], st["b2"], st["g_postffn"], st["g_next"], s2, hid, ws0)""")
open(OUT, "w").write(s)
print("wrote", OUT)
