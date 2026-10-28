"""Phase stamps in the q_len-1 attn_kernel (on top of a dev/build_stamps.py build): per CTA (blockIdx.x + gridDim.x *
blockIdx.y < 4096), tid 0's globaltimer at 0 entry, 1 PDL wait returned, 2 main loop start (q/k/v staged), 3 main loop
end, 4 merge start (pushes done), 5 merge done (before arrive_last), 6 after arrive_last, 7 exit. Export at_ph(out).
usage: python build_atph.py stamped.py out.py"""
import re, sys
SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
m = re.search(r'^ATTN_SRC\s*=\s*r?"""', s, re.M)
j = s.index('"""', m.end())
a = s[m.end():j]
k0 = a.index("__global__ void __launch_bounds__(NTHR, 2) attn_kernel(Params p, int chunk) {")
k1 = a.index("\n}\n", a.index("the request's last cluster", k0)) + 3
w = a[k0:k1]
hdr = ("__device__ unsigned long long g_atph[4096 * 8];\n"
       "#define ATPH(k) if (threadIdx.x == 0) { const unsigned c_ = blockIdx.x + gridDim.x * blockIdx.y; if (c_ < 4096) { unsigned long long t_; "
       "asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t_)); g_atph[c_ * 8 + (k)] = t_; } }\n")


def ins_after(text, anchor, add, cnt=1):
    assert text.count(anchor) == cnt, (anchor[:60], text.count(anchor))
    return text.replace(anchor, anchor + add)


def ins_before(text, anchor, add, cnt=1):
    assert text.count(anchor) == cnt, (anchor[:60], text.count(anchor))
    return text.replace(anchor, add + anchor)


w = ins_after(w, "attn_kernel(Params p, int chunk) {", "\n  ATPH(0);")
w = ins_after(w, '  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel', "\n  ATPH(1);")
w = ins_before(w, "  // ---- 3. main loop over the keys", "  ATPH(2);\n")
w = ins_before(w, "  // ---- 4. push this warp's partial rows", "  ATPH(3);\n")
w = ins_before(w, "  // ---- 5. merge this CTA's rows", "  ATPH(4);\n")
w = ins_before(w, "  if (tid == 0) s_flag[0] = arrive_last(", "  ATPH(5);\n")
w = ins_after(w, "  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, p.K);", "\n  ATPH(6);")
# exit: before the kernel's closing brace (any early returns inside are not stamped: phase 7 stays 0 there)
assert w.endswith("\n}\n")
w = w[:-2] + "  ATPH(7);\n}\n"
kt = a.rfind("template <", 0, k0)   # the kernel's template header: the stamp array goes before it
assert k0 - kt < 400, (k0 - kt)
a = a[:kt] + hdr + a[kt:k0] + w + a[k1:]
a += "\nvoid at_ph(torch::Tensor out) { cudaMemcpyFromSymbol(out.data_ptr(), g_atph, sizeof(unsigned long long) * 4096 * 8); }\n"
s = s[:m.end()] + a + s[j:]
mc = re.search(r'^ATTN_CPP\s*=\s*r?"""', s, re.M)
jc = s.index('"""', mc.end())
s = s[:jc] + "\nvoid at_ph(torch::Tensor out);\n" + s[jc:]
s = s.replace('functions=["attn_run", "at_events"]', 'functions=["attn_run", "at_events", "at_ph"]', 1)
assert '"at_ph"' in s
s = re.sub(r'"muse_layer_stmp(\d+)_attn"', r'"muse_layer_stat\1_attn"', s)
open(OUT, "w").write(s)
print("wrote", OUT)
