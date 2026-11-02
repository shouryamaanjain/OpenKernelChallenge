# Build <dst> = <src: sub_v142.py> with FP32-output variants of rd::kern and mq::kern (for the decode-layer session's
# 4608 x 8192 pooler + router matrix). BF16 output is unchanged (same instantiations, same code).
#   rd: kern gains a last template parameter OT (default __nv_bfloat16); its 10 output stores go through rd::sto(OT*, float).
#       rd_run dispatches an FP32 `out` to RD_F32_XLIST (RDXF entries: same tuple as RDX) and nothing else.
#   mq: ABL bit 20 (1048576) = FP32 output (float2 / float4 stores instead of packed BF16); MQ_LIST gets those twins.
# The FP32 instantiations: the rd / mq candidates of the pooler buckets m=16 / m=32 (K = 8192: rd KUC 16).
#   python3 scratch/peer/mk_f32out.py scratch/runs31/sub_v142.py scratch/peer/sub_v142_f32o.py muse_proj_v142f
import re, sys, ast
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
F32 = 1 << 20


def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)


# ---- rd::kern: output type template parameter + store helper
TPL = 'template <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1>\n__global__ void __launch_bounds__(WR * WK * 32'
sub1(TPL, '''__device__ __forceinline__ void sto(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
__device__ __forceinline__ void sto(float* p, float v) { *p = v; }
''' + TPL.replace('int WR = 1>', 'int WR = 1, typename OT = __nv_bfloat16>'))
k = src.index('int WR = 1, typename OT = __nv_bfloat16>')
sig = '__nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,'
j = src.index(sig, k)
assert j - k < 600, j - k
src = src[:j] + 'OT* __restrict__ out, const uint32_t* __restrict__ esc,' + src[j + len(sig):]
m0 = re.search(r'^namespace rd \{', src, re.M); e0 = src.index('}  // namespace rd', m0.start())
body = src[m0.start():e0]
body, n = re.subn(r'out\[([^\]]+)\] = __float2bfloat16_rn\((.*?)\);', r'sto(out + (\1), \2);', body)
assert n == 10, n
assert '__float2bfloat16_rn' not in body.replace('*p = __float2bfloat16_rn(v)', ''), 'rd: a BF16 store left'
src = src[:m0.start()] + body + src[e0:]

# ---- rd_run: FP32 out -> RD_F32_XLIST (RDXF: the RDX body with OT = float, opf)
i = src.index('void rd_run('); j = src.index('\n}\n', i)
fn = src[i:j]
a = fn.index('#define RDX(mt, stg, wk, cs, kuc, code)')
b = a
while True:   # the macro: backslash-continued lines
    nl = fn.index('\n', b)
    if not fn[:nl].rstrip().endswith('\\'): break
    b = nl + 1
rdx = fn[a:nl]
rdxf = rdx.replace('#define RDX(', '#define RDXF(', 1)
assert rdxf.count('kuc, opt_, wr_>') == 1 and rdxf.count('(wp, xp, op, ep,') == 1 and rdxf.count('wp, xp, op, ep, m') == 2, 'RDX body'
rdxf = rdxf.replace('kuc, opt_, wr_>', 'kuc, opt_, wr_, float>').replace('wp, xp, op, ep, m', 'wp, xp, opf, ep, m')
osc = '  const float osc = ldexpf(1.0f, -(int)((base >> 40) & 31));'
p = fn.index(osc); p = fn.index('\n', p) + 1
blk = ('  if (out.scalar_type() == at::kFloat) {   // FP32 output: only the RD_F32_XLIST instantiations\n'
       '    float* opf = (float*)out.data_ptr();\n' + rdxf + '\n'
       '#ifdef RD_F32_XLIST\n    RD_F32_XLIST\n#endif\n'
       '    TORCH_CHECK(false, "rd: no FP32-output instantiation for this configuration");\n  }\n')
fn = fn[:p] + blk + fn[p:]
src = src[:i] + fn + src[j:]

# ---- mq: ABL bit 20 = FP32 output
m0 = re.search(r'^namespace mq \{', src, re.M); e0 = src.index('}  // namespace mq', m0.start())
body = src[m0.start():e0]
olds = [('''        __nv_bfloat162 pr = __floats2bfloat162_rn(v0, v1);
        if (!(ABL & 16)) *(__nv_bfloat162*)(p.out + (size_t)tok * p.N + blk * R + row0) = pr;''',
         '''        if constexpr ((ABL & 1048576) != 0) {   // FP32 output
          if (!(ABL & 16)) *(float2*)((float*)p.out + (size_t)tok * p.N + blk * R + row0) = make_float2(v0, v1);
        } else {
        __nv_bfloat162 pr = __floats2bfloat162_rn(v0, v1);
        if (!(ABL & 16)) *(__nv_bfloat162*)(p.out + (size_t)tok * p.N + blk * R + row0) = pr;
        }'''),
        ('''      __nv_bfloat162 lo2 = __floats2bfloat162_rn(v.x, v.y), hi2 = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk; pk.x = *(uint32_t*)&lo2; pk.y = *(uint32_t*)&hi2;
      if (!(ABL & 16)) *(uint2*)(p.out + (size_t)tok * p.N + blk * R + g * 32 + row0) = pk;''',
         '''      if constexpr ((ABL & 1048576) != 0) {   // FP32 output
        if (!(ABL & 16)) *(float4*)((float*)p.out + (size_t)tok * p.N + blk * R + g * 32 + row0) = v;
      } else {
      __nv_bfloat162 lo2 = __floats2bfloat162_rn(v.x, v.y), hi2 = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk; pk.x = *(uint32_t*)&lo2; pk.y = *(uint32_t*)&hi2;
      if (!(ABL & 16)) *(uint2*)(p.out + (size_t)tok * p.N + blk * R + g * 32 + row0) = pk;
      }'''),
        ('''      __nv_bfloat162 lo2 = __floats2bfloat162_rn(v.x, v.y), hi2 = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk; pk.x = *(uint32_t*)&lo2; pk.y = *(uint32_t*)&hi2;
      if (!(ABL & 16) && tok < p.m) *(uint2*)(p.out + (size_t)tok * p.N + blk * R + own0 + ch * 4) = pk;''',
         '''      if constexpr ((ABL & 1048576) != 0) {   // FP32 output
        if (!(ABL & 16) && tok < p.m) *(float4*)((float*)p.out + (size_t)tok * p.N + blk * R + own0 + ch * 4) = v;
      } else {
      __nv_bfloat162 lo2 = __floats2bfloat162_rn(v.x, v.y), hi2 = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk; pk.x = *(uint32_t*)&lo2; pk.y = *(uint32_t*)&hi2;
      if (!(ABL & 16) && tok < p.m) *(uint2*)(p.out + (size_t)tok * p.N + blk * R + own0 + ch * 4) = pk;
      }''')]
for old, new in olds:
    assert body.count(old) == 1, old[:80]
    body = body.replace(old, new)
src = src[:m0.start()] + body + src[e0:]
sub1('''  p.w = (const uint8_t*)w.data_ptr(); p.out = (__nv_bfloat16*)out.data_ptr();''',
     '''  TORCH_CHECK((out.scalar_type() == at::kFloat) == ((abl & 1048576) != 0), "mq: FP32 out <=> ABL bit 20");
  p.w = (const uint8_t*)w.data_ptr(); p.out = (__nv_bfloat16*)out.data_ptr();   // FP32 out: the kernel casts to float*''')

# ---- the FP32 instantiations: pooler m=16 rd / m=32 mq candidates
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
rdx_all = [tuple(int(v) for v in e) for e in re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', src)]
rdf, mqf = [], []
for key in (('pooler', 16), ('pooler', 32)):
    for c in cd[key]:
        if c[0] == 'rd':
            ks = sorted({e[4] for e in rdx_all if e[:4] == tuple(c[1:5]) and e[5] == c[5]})
            assert ks, c
            for kuc in ks:
                t = tuple(c[1:5]) + (kuc, c[5])
                if t not in rdf: rdf.append(t)
        elif c[0] == 'mq':
            t = tuple(c[1:7]) + (c[7] | F32, c[8] if len(c) > 8 else 1)
            if t not in mqf: mqf.append(t)
xl = re.search(r'^#define RD_XLIST .*$', src, re.M)
src = src.replace(xl.group(0), xl.group(0) + '\n#define RD_F32_XLIST ' + ' '.join(f'RDXF({", ".join(map(str, t))})' for t in rdf), 1)
ml = [mm for mm in re.finditer(r'#define MQ_LIST\(X\) (.*)', src)]
assert len(ml) == 2, len(ml)   # the build's list, then the #ifndef default
mm = ml[0]
src = src[:mm.end()] + ' ' + ' '.join(f'X({", ".join(map(str, t))})' for t in mqf) + src[mm.end():]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes; rd FP32', rdf, '; mq FP32', mqf)
