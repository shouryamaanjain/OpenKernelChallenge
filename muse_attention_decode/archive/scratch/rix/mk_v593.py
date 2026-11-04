# sub_v593.py = sub_v592.py + RIX for attn8ys (verify16 sliding): the gatherer loads the first GWIX tiles' page-table entries with
# coalesced register loads (one LDG.32 per thread per tile, then st.shared into idxr's layout) instead of 4-byte cp.async (LDGSTS.32
# is processed ~1 copy / clk / SM and its ~768-1536 copies sit in front of the prologue gathers). Template flag RIX (default false:
# every existing instance byte-identical); host bit 57 (free on the q_len-8 sliding paths: BALQ uses 57-62 only on verify full);
# knob YS_RIX.
import sys
src = open(sys.argv[1]).read()

def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, (n, old[:80])
    src = src.replace(old, new)

rep("template <int CC, bool LR = false, bool SP = false, bool DC = false, int FLY = 0>   // cluster size; LR: late slot release",
    "template <int CC, bool LR = false, bool SP = false, bool DC = false, int FLY = 0, bool RIX = false>   // cluster size; LR: late slot release")

old_pro = """  if (is_gather) {
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // barrier inits (thread 384) seen by the warpgroup
    for (int tl = 0; tl < GWPD; tl++) issue_idx(tl);
    cp_commit();
    for (int tl = GWPD; tl < GWIX; tl++) issue_idx(tl);
    cp_commit();
    clip();
    cp_wait<1>();
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // the first tiles' entries landed in every producer thread
    for (int tl = 0; tl < GWPD; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GSW)));   // one phase per tile, also the prologue's
    for (int tl = 0; tl < GWPD; tl++) {
      issue_gather(tl, false);
      cp_commit();
      if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % GSW));
    }
    cp_wait<GWPD>();
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");
    for (int tl = GWPD; tl < GWIX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GSW)));
  } else {
    cs = p.qk_scale * ks * 1.4426950408889634f;"""
new_pro = """  if (is_gather) {
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // barrier inits (thread 384) seen by the warpgroup
    if constexpr (RIX) {   // the first GWIX tiles' entries by coalesced register loads (thread wtid: token wtid of each tile)
      int ev[GWIX];
      #pragma unroll
      for (int tl = 0; tl < GWIX; tl++) {
        const int pos = p0 + ptile(tl) * TW + wtid;
        ev[tl] = (tl < ntiles && pos < maxpos) ? __ldg(ptab + pos) : 0;
      }
      #pragma unroll
      for (int tl = 0; tl < GWIX; tl++)
        if (tl < ntiles) idxr[(tl % (2 * GSW)) * TW + 4 * (wtid & 31) + (wtid >> 5)] = ev[tl];
      clip();
      asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // every producer thread's entries are in idxr
      for (int tl = 0; tl < GWIX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GSW)));   // one phase per tile (as the cp.async path)
      for (int tl = 0; tl < GWPD; tl++) {
        issue_gather(tl, false);
        cp_commit();
        if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % GSW));
      }
    } else {
    for (int tl = 0; tl < GWPD; tl++) issue_idx(tl);
    cp_commit();
    for (int tl = GWPD; tl < GWIX; tl++) issue_idx(tl);
    cp_commit();
    clip();
    cp_wait<1>();
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // the first tiles' entries landed in every producer thread
    for (int tl = 0; tl < GWPD; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GSW)));   // one phase per tile, also the prologue's
    for (int tl = 0; tl < GWPD; tl++) {
      issue_gather(tl, false);
      cp_commit();
      if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % GSW));
    }
    cp_wait<GWPD>();
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");
    for (int tl = GWPD; tl < GWIX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GSW)));
    }
  } else {
    cs = p.qk_scale * ks * 1.4426950408889634f;"""
rep(old_pro, new_pro)

rep(": attn8ys_kernel<3, true>)))) : (ysp ? attn8ys_kernel<3, false, true> : attn8ys_kernel<3>))",
    ": (((pt_prefetch >> 57) & 1) ? attn8ys_kernel<3, true, false, false, 0, true> : attn8ys_kernel<3, true>))))) : (ysp ? attn8ys_kernel<3, false, true> : attn8ys_kernel<3>))")

rep('"muse_attn_v592"', '"muse_attn_v593"')
rep("YS_FL = 0                # attn8ys", "YS_RIX = True            # attn8ys (verify16 sliding, LR): prologue page-table entries by register loads (bit 57; template RIX)\nYS_FL = 0                # attn8ys")
rep("""                  | ((1 << 54) if (YS_LR and length == 8 and cfg["window"]) else 0)""",
    """                  | ((1 << 54) if (YS_LR and length == 8 and cfg["window"]) else 0)
                  | ((1 << 57) if (YS_RIX and length == 8 and cfg["window"]) else 0)""")
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2], len(src))
