"""XPRE (decode layer x moe session, Nov 4): XMOE_pre, a "tables precomputed" entry for the external WGS kernel.
A runtime switch: passing a 5th scratch tensor (the routing image) to okc_run sets p.xpre = 1, and the kernel then
  - copies the image (an okc::Smem byte image with route()'s tables + jrow, built by okc_route_image) into shared memory
    right after the PDL wait, instead of running route() and the jrow scan,
  - skips wgs_gather (xA is written by the caller: local routes only, the KPERM3 per-stage layout of wgs_gather),
  - skips the x producer's xready wait (phase A's x is in xA before the launch: a plain PDL dependency).
Each CTA's x-producer warp still computes its own stream-K ranges from the image (+ the RTC cost tables it has).
Also adds the image builder: __device__ okc_route_image(p, S, img) (route() + jrow in one CTA of NT threads with a
whole okc::Smem in dynamic shared memory; writes the Smem bytes, then jof[q] = pair q's job as unsigned char at
img + round128(sizeof(Smem))), a one-CTA kernel okc_prep_kernel and the host entry okc_prep(ids, img, M, lo, nloc),
plus okc_xpre_img_bytes() (bytes an image needs: round128(sizeof(Smem)) + EMAX).
Works on the moe session's sub_v296-style files (indented) and on the decode layer's embed (stripped indentation):
anchors match whole lines by their stripped text inside the _X_CUDA_SRC / _X_CPP_SRC regions.
usage: python build_xpre.py in.py out.py"""
import sys

src_f, out_f = sys.argv[1:3]
s = open(src_f).read()


def region(start_marker):
    a = s.index(start_marker)
    b = s.index("\n'''", a + len(start_marker))
    return a, b


def rep_line(stripped_old, new_lines, start_marker="_X_CUDA_SRC = r'''", where="replace", count=1):
    """Replace (or insert before / after) the unique line whose stripped text is stripped_old, inside the region."""
    global s
    a, b = region(start_marker)
    body = s[a:b]
    lines = body.split("\n")
    hits = [i for i, ln in enumerate(lines) if ln.strip() == stripped_old]
    assert len(hits) == count, (len(hits), stripped_old)
    i = hits[0]
    ind = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
    new = [ind + x if x else x for x in new_lines]
    if where == "replace":
        lines[i:i + 1] = new
    elif where == "before":
        lines[i:i] = new
    else:
        lines[i + 1:i + 1] = new
    s = s[:a] + "\n".join(lines) + s[b:]


def rep_startswith(prefix, new_fn, start_marker="_X_CUDA_SRC = r'''"):
    """Rewrite the unique line whose stripped text starts with prefix: new_fn(stripped line) -> new stripped line."""
    global s
    a, b = region(start_marker)
    body = s[a:b]
    lines = body.split("\n")
    hits = [i for i, ln in enumerate(lines) if ln.strip().startswith(prefix)]
    assert len(hits) == 1, (len(hits), prefix)
    i = hits[0]
    ind = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
    lines[i] = ind + new_fn(lines[i].strip())
    s = s[:a] + "\n".join(lines) + s[b:]


# 1. Params: the switch and the image pointer
rep_startswith("unsigned long long wgsPA, wgsPB;", lambda ln: ln + "\n  int xpre;                  // XPRE: 1 = routing tables "
               "from ximg, x from xA (no route / jrow / gather / xready wait)\n  const unsigned char* ximg; // XPRE: the okc::Smem "
               "routing image (okc_route_image)")
# 2. launcher: a 5th scratch tensor is the image
rep_line("p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;",
         ["p.ximg = scratch.size() > 4 ? (const unsigned char*)scratch[4].data_ptr() : nullptr;  // XPRE",
          "p.xpre = p.ximg != nullptr;"], where="after")
# 3. moe_fused: the image into shared memory right after the producers branch off (before any use of S)
rep_line("for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)",
         ["if (p.xpre) {  // XPRE: route()'s tables + jrow come as one okc::Smem image (okc_route_image, by the caller)",
          "  const uint4* isrc = reinterpret_cast<const uint4*>(p.ximg);",
          "  uint4* idst = reinterpret_cast<uint4*>(&S);",
          "  for (int i = tid; i < (int)((sizeof(Smem) + 15) / 16); i += NT) idst[i] = __ldg(isrc + i);",
          "  CTA_SYNC();",
          "}"], where="before")
# 4. no route() under XPRE (its CTA_SYNC still orders thread 0's inits before the rest)
rep_line("route(p, S);", ["if (p.xpre) CTA_SYNC(); else route(p, S);  // XPRE: tables from the image"])
# 5. no jrow scan under XPRE (the image carries jrow)
a, b = region("_X_CUDA_SRC = r'''")
body = s[a:b]
lines = body.split("\n")
hits = [i for i in range(len(lines) - 1)
        if lines[i].strip().startswith("if (tid < 32) {") and lines[i + 1].strip() == "const int nj = S.njF + S.njS;"]
assert len(hits) == 1, len(hits)
i = hits[0]
lines[i] = lines[i].replace("if (tid < 32) {", "if (tid < 32 && !p.xpre) {  // (XPRE: jrow from the image)")
s = s[:a] + "\n".join(lines) + s[b:]
# 6. no gather under XPRE (the caller wrote xA)
rep_line("wgs_gather(p, S);", ["if (!p.xpre) wgs_gather(p, S);  // XPRE: xA written by the caller"])
# 7. the x producer does not wait for xready under XPRE
rep_startswith("if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j)",
               lambda ln: ln.replace("if (!pb && !(OKC_WGSX & 8)) {", "if (!pb && !p.xpre && !(OKC_WGSX & 8)) {", 1))
# 8. the image builder (device function + one-CTA kernel), placed right before moe_fused's template line
_a, _b = region("_X_CUDA_SRC = r'''")
_lines = s[_a:_b].split("\n")
_k = [i for i, ln in enumerate(_lines) if ln.strip() == "__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {"]
assert len(_k) == 1, len(_k)
_tmpl = _lines[_k[0] - 1].strip()
assert _tmpl.startswith("template"), _tmpl
rep_line(_tmpl, [
    "// XPRE: the routing image XMOE_pre reads. route() + the jrow scan in this CTA (exactly NT threads: CTA_SYNC is a",
    "// named barrier of NT; a whole okc::Smem in dynamic shared memory), then the Smem bytes to img and, at",
    "// img + round128(sizeof(Smem)), jof[q] = the job of sorted pair q (unsigned char, q < 8 M). Needs only p.topk_ids,",
    "// p.M, p.lo, p.nloc. Lookup for token t, slot s: q = pos[8t+s] (-1: not local), j = jof[q], r = q - jS[j];",
    "// xA row r of job j: bf16 base jrow[j] * HD, uint4 ((st * ntt + (r >> 3)) * 32 + G) * 8 + (r & 7), ntt = npad / 8.",
    "__device__ void okc_route_image(const Params& p, Smem& S, unsigned char* img) {",
    "  const int tid = threadIdx.x;",
    "  route(p, S);",
    "  if (tid < 32) {",
    "    const int nj = S.njF + S.njS;",
    "    int carry = 0;",
    "    for (int j0 = 0; j0 < nj; j0 += 32) {",
    "      const int j = j0 + tid;",
    "      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;",
    "      int incl = v;",
    "#pragma unroll",
    "      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }",
    "      if (j < nj) S.jrow[j] = carry + incl - v;",
    "      carry += __shfl_sync(0xffffffffu, incl, 31);",
    "    }",
    "    if (tid == 0) S.jrow[nj] = carry;",
    "  }",
    "  CTA_SYNC();",
    "  const uint4* src = reinterpret_cast<const uint4*>(&S);",
    "  uint4* dst = reinterpret_cast<uint4*>(img);",
    "  for (int i = tid; i < (int)((sizeof(Smem) + 15) / 16); i += NT) dst[i] = src[i];",
    "  unsigned char* jof = img + ((sizeof(Smem) + 127) / 128) * 128;",
    "  const int nj = S.njF + S.njS;",
    "  for (int j = 0; j < nj; ++j)",
    "    for (int r = tid; r < S.jC[j]; r += NT) jof[S.jS[j] + r] = (unsigned char)j;",
    "}",
    "__global__ void __launch_bounds__(NT, 1) okc_prep_kernel(Params p, unsigned char* img) {",
    "  Smem& S = *reinterpret_cast<Smem*>(smem_raw);",
    "  okc_route_image(p, S, img);",
    "}",
    _tmpl])
# 9. host entries (after the launcher's namespace: appended at the end of the CUDA source) + their declarations
a, b = region("_X_CUDA_SRC = r'''")
s = s[:b] + """
// XPRE host entries: the one-CTA image builder (stand-alone use / tests) and the image size
void okc_prep(torch::Tensor ids, torch::Tensor img, int64_t M, int64_t lo, int64_t nloc) {
  okc::Params p;
  memset(&p, 0, sizeof(p));
  p.topk_ids = ids.data_ptr<int>();
  p.M = (int)M; p.lo = (int)lo; p.nloc = (int)nloc;
  const int sm = (int)sizeof(okc::Smem);
  cudaFuncSetAttribute(okc::okc_prep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
  okc::okc_prep_kernel<<<1, okc::NT, sm, at::cuda::getCurrentCUDAStream()>>>(p, (unsigned char*)img.data_ptr());
}
int64_t okc_xpre_img_bytes() { return (int64_t)(((sizeof(okc::Smem) + 127) / 128) * 128 + okc::EMAX); }""" + s[b:]
a, b = region("_X_CPP_SRC = r'''")
s = s[:b] + """
void okc_prep(torch::Tensor ids, torch::Tensor img, int64_t M, int64_t lo, int64_t nloc);
int64_t okc_xpre_img_bytes();""" + s[b:]
# 10. export them
n = s.count('functions=["okc_run"')
assert n == 1, n
s = s.replace('functions=["okc_run"', 'functions=["okc_prep", "okc_xpre_img_bytes", "okc_run"', 1)
compile(s, out_f, "exec")
open(out_f, "w").write(s)
print("wrote", out_f)
