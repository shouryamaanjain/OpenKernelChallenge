"""v335 = v334 + OGTRIG: muse_bf16_proj's og (the T = 128 o-proj, launched without PDL) releases its dependents at entry,
so bnd5 (PDL; it bulk-loads the residual-stream row before its wait) launches beside og instead of after it.
usage: python dev/build_v335.py   (reads sub_v334.py, writes sub_v335.py)"""
SRC, OUT = "sub_v334.py", "sub_v335.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


rep("""  using GG = Geo<NT, NWG, KQ, STG, KB, MW>;
  constexpr int TN = GG::TN;
  extern __shared__ __align__(1024) unsigned char smem_raw[];""",
    """  using GG = Geo<NT, NWG, KQ, STG, KB, MW>;
  constexpr int TN = GG::TN;
#if OG_TRIG
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // v335: bnd5 may launch (it waits for our completion)
#endif
  extern __shared__ __align__(1024) unsigned char smem_raw[];""")
rep('_px = load_inline("muse_layer_v329_px", cpp_sources=PX_CPP, cuda_sources=PX_SRC, functions=["dg_run", "og_run"],\n'
    '                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],',
    '_px = load_inline("muse_layer_v335_px" + ("t" if _OGTRIG else ""), cpp_sources=PX_CPP, cuda_sources=PX_SRC, functions=["dg_run", "og_run"],\n'
    '                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", f"-DOG_TRIG={_OGTRIG}"],')
rep('_PX = int(os.environ.get("MUSE_PX", "3"))', '_PX = int(os.environ.get("MUSE_PX", "3"))\n_OGTRIG = int(os.environ.get("MUSE_OGTRIG", "1"))   # v335: og releases bnd5 at entry')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
