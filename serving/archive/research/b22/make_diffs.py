"""Build the E21-4 proposed diffs (Batch 22 C) against the wt-b snapshot in base/. Each item is a separate diff
against the snapshot; all.diff applies them together. Run: python3 -I make_diffs.py"""
import difflib
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
K = "python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts.cuh"
O = "python/sglang/kernels/ops/moe/muse_spark_nvfp4_experts.py"
SRC = {K: (HERE / "base/nvfp4_experts.cuh").read_text(), O: (HERE / "base/muse_spark_nvfp4_experts.py").read_text()}


def rep(text, old, new):
    assert text.count(old) == 1, old[:80]
    return text.replace(old, new)


ITEMS = {}

ITEMS["c1_drop_wkg"] = {K: [
    ("""__host__ __device__ constexpr int wkg(int nv) {
  return 1;
}
__host__ __device__ constexpr int wstages(int nv) {
  return 32 / wkg(nv);
}
__host__ __device__ constexpr int wst(int nv) {
  return wmt(nv) * wkg(nv) * GRAN;
}
""", """constexpr int WSTAGES = HD / 128;  // stages of a W unit: one granule (128 K) each
__host__ __device__ constexpr int wst(int nv) {
  return wmt(nv) * GRAN;
}
"""),
    ("""    const int kg = w ? wkg(d.nv) : 1;
    for (int st = 0; st < (w ? wstages(d.nv) : 1); st++, n++) {""",
     """    for (int st = 0; st < (w ? WSTAGES : 1); st++, n++) {"""),
    ("const uint32_t bytes = d.nv * 256 * wkg(d.nv);", "const uint32_t bytes = d.nv * 256;"),
    ("""    const int kg = wkg(NV), jj = j % (2 * kg);
    uint8_t* dst =
        p.xp + S.wqoff[o] + (size_t)ps * NV * 8192 + (j / (2 * kg)) * NV * 256 * kg + (nn >> 3) * 256 + (nn & 7) * 16;""",
     """    const int jj = j % 2;
    uint8_t* dst = p.xp + S.wqoff[o] + (size_t)ps * NV * 8192 + (j / 2) * NV * 256 + (nn >> 3) * 256 + (nn & 7) * 16;"""),
    ("constexpr int NST = wstages(NV);", "constexpr int NST = WSTAGES;"),
    ("for (int st = 0; st < wstages(NV); st++) {", "for (int st = 0; st < WSTAGES; st++) {"),
    ("n += wstages(d.nv);", "n += WSTAGES;"),
]}

ITEMS["c2_nslot_assert"] = {K: [
    ('static_assert(NSLOT % 2 == 0, "double W stages take slot pairs");',
     'static_assert(NSLOT >= 2, "the first two A units are requested into slots 0 and 1 at kernel start");'),
]}

ITEMS["c3_run_w_comment"] = {K: [
    ("""// (decoded weights from registers, the token tile from the stage's slot). A stage's slot is released once the next
// stage's first commit group is in flight (no drain at stage boundaries).""",
     """// (decoded weights from registers, the token tile from the stage's slot). A stage waits for all its wgmma groups
// before it releases its slot."""),
]}

ITEMS["c4_tile_pad_one_source"] = {
    K: [
        ("""// Rows the packed token tiles pad: a pass pads to a multiple of 16 tokens, and a launch has at most 160 passes.
constexpr int TILE_PAD_ROWS = 64 * 160;
""", ""),
        ("""constexpr int MAXPAIRS = MAXM * TOPK;
""", """constexpr int MAXPAIRS = MAXM * TOPK;
// Padding rows of a launch's packed W-pass tiles: at most 16 P - 1 per expert of P passes (nv rounds ceil(ne / P)
// up to 16), and a launch has at most (MAXPAIRS + NEXP (WMAXN - 1)) / WMAXN passes. Mirrored in the Python op.
constexpr int TILE_PAD_ROWS = 16 * ((MAXPAIRS + NEXP * (WMAXN - 1)) / WMAXN) - NEXP;
"""),
    ],
    O: [
        ("""# Packed operand tiles: every route plus padding of each expert pass to 64 rows.
_TILE_SCRATCH_BYTES = (_MAX_PAIRS + 64 * 160) * 2 * HIDDEN_SIZE
""", """# Kernel WMAXN: routes of the widest expert pass.
_MAX_ROUTES_PER_PASS = 128
# Kernel TILE_PAD_ROWS: padding rows of a launch's packed operand tiles (the kernel checks the size).
_TILE_PAD_ROWS = (
    16 * ((_MAX_PAIRS + NUM_LOCAL_EXPERTS * (_MAX_ROUTES_PER_PASS - 1)) // _MAX_ROUTES_PER_PASS)
    - NUM_LOCAL_EXPERTS
)
# Packed operand tiles: every route plus the padding of the expert passes.
_TILE_SCRATCH_BYTES = (_MAX_PAIRS + _TILE_PAD_ROWS) * 2 * HIDDEN_SIZE
"""),
        ('"""Per-device scratch shared by every layer (0.57 GB); calls on a device must be',
         '"""Per-device scratch shared by every layer (0.43 GB); calls on a device must be'),
    ],
}

ITEMS["c5_wide_cost_origin"] = {K: [
    ("""// Wide units (8 m-tiles): WC64 scaled by the stage time. Measured on H100 for 96 and 128 tokens (920 and 1088
// cycles per stage against 1383 at 64); 80 and 112 are interpolated.""",
     """// Wide units (8 m-tiles): WC64 x stage cycles / 1383, measured on H100 (920 at 96 and 1088 at 128 tokens);
// 80 and 112 are picked by hand between them (linear: 147 and 177). Re-tune on H200 with the stage loop."""),
]}

# optional extras (not in the E21-4 list proper)
ITEMS["c6_staging_assert_w_only"] = {K: [
    ('static_assert(NPART * NCW * 32 * 16 >= 64 * 256 && NPART * NCW * 32 * 16 >= WMAXN * 128, "W13 staging tile");',
     'static_assert(\n    !HAS_W_PATH || (NPART * NCW * 32 * 16 >= 64 * 256 && NPART * NCW * 32 * 16 >= WMAXN * 128),\n'
     '    "W13 staging tile");'),
]}
ITEMS["c7_pass_of_route_closed_form"] = {K: [
    ("""    int ps = 0;
    while ((ps + 1) * cnt / P <= t)
      ps++;""",
     """    // the pass holding route t (passes end at (ps + 1) cnt / P, rounded down); one division, not up to P
    const int ps = ((t + 1) * P + cnt - 1) / cnt - 1;"""),
]}


def udiff(path, a, b):
    return "".join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), "a/" + path, "b/" + path, n=3))


def main():
    allnew = dict(SRC)
    for name, edits in ITEMS.items():
        out = []
        for path, pairs in edits.items():
            new = SRC[path]
            for old, nw in pairs:
                new = rep(new, old, nw)
                allnew[path] = rep(allnew[path], old, nw)
            out.append(udiff(path, SRC[path], new))
        (HERE / "diffs" / f"{name}.diff").write_text("".join(out))
    combined = "".join(udiff(p, SRC[p], allnew[p]) for p in (K, O))
    (HERE / "diffs" / "all.diff").write_text(combined)
    (HERE / "work_nvfp4_experts.cuh").write_text(allnew[K])
    left = [l for l in allnew[K].splitlines() if "wkg" in l or "wstages" in l]
    print("leftover wkg / wstages references:", left)
    print("written:", sorted(p.name for p in (HERE / "diffs").iterdir()))


main()
