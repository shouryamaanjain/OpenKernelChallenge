# setmaxnreg ordering fix: producers re-grow their registers only after every consumer has grown its own
# (named barrier 14: consumers arrive right after setmaxnreg.inc, producers sync before theirs).
# Without it, a producer that finishes early (a CTA with no tiles) can take back the registers a consumer is
# still waiting for, and the CTA deadlocks. Usage: fix_regs.py <in.py> <out.py> [module-suffix]
import re, sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
if len(sys.argv) > 3:
    s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}{sys.argv[3]}"', s)
if "DEVI void named_arrive(" not in s:
    s = s.replace('DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\\n" :: "r"(id), "r"(n) : "memory"); }',
                  'DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\\n" :: "r"(id), "r"(n) : "memory"); }\n'
                  'DEVI void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\\n" :: "r"(id), "r"(n) : "memory"); }', 1)
def patch(kernel_sig, end_marker, cons_inc, prod_inc, nthr):
    global s
    k0 = s.index(kernel_sig)
    k1 = s.index(end_marker, k0)
    b = s[k0:k1]
    ci = f'    asm volatile("setmaxnreg.inc.sync.aligned.u32 {cons_inc};\\n" ::: "memory");\n'
    assert b.count(ci) == 1, (kernel_sig, ci)
    b = b.replace(ci, ci + f"    named_arrive(14, {nthr});   // registers granted: producers may now re-grow theirs\n")
    pi = f'    asm volatile("setmaxnreg.inc.sync.aligned.u32 {prod_inc};\\n" ::: "memory");\n'
    n = b.count(pi)
    assert n >= 1, (kernel_sig, pi)
    b = b.replace(pi, f"    named_bar(14, {nthr});      // ... only after both consumers grew theirs (else a deadlock)\n" + pi)
    s = s[:k0] + b + s[k1:]
    return n
n8v = patch("__global__ void __maxnreg__(120) attn8v_kernel(Params p, int chunk) {",
            "// ---------------------------------------------------------------- q_len 8, one KV head per CTA", 192, 120, "NT9")
n8w = patch("__global__ void __launch_bounds__(NT8, 1) attn8w_kernel(Params p, int chunk) {",
            "constexpr int NT9 = 512;", 224, 168, "NT8")
open(dst, "w").write(s)
print("ok attn8v producer sites", n8v, "attn8w producer sites", n8w)
