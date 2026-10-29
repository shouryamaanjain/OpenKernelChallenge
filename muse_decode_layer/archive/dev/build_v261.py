# v261 = v260 + the absorbed o-proj for T <= 32 (opk TN 16 / 32 instances; knob _ABSMAXT, default 8 = v260)
import sys

SRC, DST = sys.argv[1] if len(sys.argv) > 1 else "sub_v260.py", sys.argv[2] if len(sys.argv) > 2 else "sub_v261.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


rep('''    const int T = og.size(0);
    TORCH_CHECK(T <= 8 && wP.size(0) == 36 * 128 && wO.size(0) == 100 * 16, "opk: T <= 8, pr_c / oa_c tiles");
    CUtensorMap pm, om;
    make_map_rows(&pm, b1.data_ptr(), T, 8192, 8);
    make_map_rows(&om, og.data_ptr(), T, 1024, 8);
    constexpr int SP = 6, SO = 8, STG = CT_SLOT + 1024;
    const size_t sm = (size_t)(SP + SO) * STG + 2 * (SP + SO) * 8 + 1024;
    auto k = opk_kernel<8, SP, SO>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3((int)grid), dim3(352), sm, at::cuda::getCurrentCUDAStream(), pm, om,
               (const unsigned char*)wP.data_ptr(), (const int*)eoP.data_ptr<int>(), (const int4*)esP.data_ptr<int>(),
               (const unsigned char*)wO.data_ptr(), (const int*)eoO.data_ptr<int>(), (const int4*)esO.data_ptr<int>(),
               (const float*)s.data_ptr<float>(), (const float*)gA.data_ptr<float>(), (__nv_bfloat16*)b1.data_ptr(),
               (const __nv_bfloat16*)og.data_ptr(), ps.data_ptr<float>(), pa.data_ptr<float>(), a.data_ptr<float>(), T);
}''', '''    const int T = og.size(0);
    TORCH_CHECK(T <= 32 && wP.size(0) == 36 * 128 && wO.size(0) == 100 * 16, "opk: T <= 32, pr_c / oa_c tiles");
    const int TN = T <= 8 ? 8 : T <= 16 ? 16 : 32;
    CUtensorMap pm, om;
    make_map_rows(&pm, b1.data_ptr(), T, 8192, TN);
    make_map_rows(&om, og.data_ptr(), T, 1024, TN);
#define OPK_LAUNCH(TN_, SP_, SO_) { \\
        constexpr int STG = CT_SLOT + ((TN_ * 128 + 1023) / 1024) * 1024; \\
        const size_t sm = (size_t)(SP_ + SO_) * STG + 2 * (SP_ + SO_) * 8 + 1024; \\
        auto k = opk_kernel<TN_, SP_, SO_>; \\
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); \\
        launch_pdl(k, dim3((int)grid), dim3(352), sm, at::cuda::getCurrentCUDAStream(), pm, om, \\
                   (const unsigned char*)wP.data_ptr(), (const int*)eoP.data_ptr<int>(), (const int4*)esP.data_ptr<int>(), \\
                   (const unsigned char*)wO.data_ptr(), (const int*)eoO.data_ptr<int>(), (const int4*)esO.data_ptr<int>(), \\
                   (const float*)s.data_ptr<float>(), (const float*)gA.data_ptr<float>(), (__nv_bfloat16*)b1.data_ptr(), \\
                   (const __nv_bfloat16*)og.data_ptr(), ps.data_ptr<float>(), pa.data_ptr<float>(), a.data_ptr<float>(), T); }
    if (TN == 8) OPK_LAUNCH(8, 6, 8)
    else if (TN == 16) OPK_LAUNCH(16, 6, 7)
    else OPK_LAUNCH(32, 5, 6)
#undef OPK_LAUNCH
}''')
rep('''        st["absB1"] = torch.zeros((8, HIDDEN), dtype=torch.bfloat16, device=dev)
        st["abs_acc"] = torch.zeros(8 * HIDDEN + 2 * 8 * 4352, dtype=torch.float32, device=dev)   # a | ps | pa: zero at rest
        st["rr"] = torch.zeros(8, dtype=torch.float32, device=dev)''',
    '''        st["absB1"] = torch.zeros((GEMV_MAX_T, HIDDEN), dtype=torch.bfloat16, device=dev)
        st["abs_acc"] = torch.zeros(GEMV_MAX_T * (HIDDEN + 2 * 4352), dtype=torch.float32, device=dev)   # a | ps | pa: zero at rest
        st["rr"] = torch.zeros(GEMV_MAX_T, dtype=torch.float32, device=dev)''')
rep('''    abs_ = bool(_ABS and T <= 8)
    if abs_:   # v260: the absorbed o-proj (opk): o-proj + pooler + router in one kernel; no bnd4 #1, no pooler kernel
        acc = st["abs_acc"]
        a = acc[:T * HIDDEN].view(T, HIDDEN)
        ps = acc[8 * HIDDEN:8 * HIDDEN + T * 4352].view(T, 4352)
        pa = acc[8 * HIDDEN + 8 * 4352:8 * HIDDEN + 8 * 4352 + T * 4352].view(T, 4352)''',
    '''    abs_ = bool(_ABS and T <= _ABSMAXT)
    if abs_:   # v260: the absorbed o-proj (opk): o-proj + pooler + router in one kernel; no bnd4 #1, no pooler kernel
        acc = st["abs_acc"]
        X = GEMV_MAX_T
        a = acc[:T * HIDDEN].view(T, HIDDEN)
        ps = acc[X * HIDDEN:X * HIDDEN + T * 4352].view(T, 4352)
        pa = acc[X * HIDDEN + X * 4352:X * HIDDEN + X * 4352 + T * 4352].view(T, 4352)''')
rep('''_ABSGF = int(os.environ.get("MUSE_ABSGF", "132"))   # opk grid, full layers''',
    '''_ABSGF = int(os.environ.get("MUSE_ABSGF", "132"))   # opk grid, full layers
_ABSMAXT = int(os.environ.get("MUSE_ABSMAXT", "8"))   # v261: the absorbed o-proj up to this many tokens (<= 32)''')
rep('_ext = load_inline("muse_layer_v260"', '_ext = load_inline("muse_layer_v261"')
open(DST, "w").write(s)
print("wrote", DST, len(s))
