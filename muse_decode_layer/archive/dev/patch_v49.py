"""sub_v49 = sub_v48 with T > 128 qkv / pooler+router on the uncompressed SS wgemm (wgemmc's RS decode at a 256-token
tile needs ~210 registers, but a 9-warp CTA puts 3 warps on one SM sub-partition: 16K regs / 96 threads = 168 max;
at 256 tokens the GEMMs are compute-bound, so the 12-bit stream saves little there)."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v48.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v49.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


rep("template <int TN, int S>\n__global__ void __maxnreg__(224)   // 288 threads; TN = 256 needs ~210 registers (launch bounds cap at 168)\nwgemmc_kernel(",
    "template <int TN, int S>\n__global__ void __launch_bounds__(288, 1)\nwgemmc_kernel(")
rep("""    int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : T <= 32 ? 32 : T <= 64 ? 64 : T <= 128 ? 128 : 256;
    TORCH_CHECK(T <= 256, "wgemmc: T > 256");""", """    int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : T <= 32 ? 32 : T <= 64 ? 64 : 128;
    TORCH_CHECK(T <= 128, "wgemmc: T > 128");""")
rep("""    else if (TN == 128) wgemmc_launch<128, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else wgemmc_launch<256, 4>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);""",
    """    else wgemmc_launch<128, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);""")
# prepare: uncompressed tile packs of qkv and pooler+router for T > 128
rep("""        "qkv_c": _ct_compress(weights["qkv_gate"].contiguous()),""", """        "qkv_c": _ct_compress(weights["qkv_gate"].contiguous()),
        "qkv_t": _pack_tiles(weights["qkv_gate"].contiguous()),
        "pr_t": _pack_tiles(torch.cat([weights["pooler"], hi, lo], 0).contiguous()),""")
rep("""        ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv, qkv, QKV_N, QKV_N, 1, ws, 10)""",
    """        if T <= 128:
            ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv, qkv, QKV_N, QKV_N, 1, ws, 10)
        else:
            ext.wgemm(st["qkv_t"], data["attn_input"], qkv, qkv, QKV_N, QKV_N, 1, ws, 10)""")
rep("""        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW)""",
    """        if T <= 128:
            ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW)
        else:
            ext.wgemm(st["pr_t"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW)""")
for a, b in (('"muse_layer_v48"', '"muse_layer_v49"'), ('"muse_layer_v48_attn"', '"muse_layer_v49_attn"'),
             ('"muse_layer_v48_moe"', '"muse_layer_v49_moe"')):
    rep(a, b)
open(OUT, "w").write(s)
print("wrote", OUT)
