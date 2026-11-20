# Porting notes (muse_attention_decode, Nov 3) -- for the decode-layer work
All changes are in sub_v561.py (generators in scratch/lr/mk_v554.py .. mk_v559.py; v553 from scratch/hsb + the attn8bq parity).

1. attn8bq incremental ring parity (v553; always on): in attn8bq's consumer loop the full-barrier parity ((it + 2) / QS) & 1 is kept
   incrementally (`ph2_ ^= (sl2 + 2 >= QS)`), removing an IMAD.HI division per tile (QS = 9). attn8q keeps the division (re-scheduled
   worse with it). Local L2-hot v32f -0.4%.
2. LR (v554) = LATEREL for attn8g3 / attn8ys: the ring-slot empty mbarrier.arrive moves from right after the V^T named barrier to
   right after wg_commit() (register-pinned leader flag), plus incremental slot / parity (sl_, sl3_, ph3_). Template bool LR;
   host bits 53 (attn8g3: V1F + FX C3 / C2) and 54 (attn8ys). Python G3_LR / G3_LR_SHAPES / YS_LR. Deadlock-free for static it+3
   assignment (tile it + 3 needs only releases of tiles <= it + 3 - GS3 < it). Local: v16s -0.07, v32s -0.12 us; v1f neutral.
3. SP (v555): speculative softmax for attn8g3 (softmax_h_spec) and attn8ys (new softmax_w_spec, 128-key tiles): template bool SP;
   bits 58 / 59; Python G3_SP / G3_SP_SHAPES / YS_SP. Local: loses on v1f / v16s; v32s -0.4 L2-hot, ~0 real.
4. FB (v556): fair startup burst (attn_kernel template bool FB: prologue gathers tile 0 only; iteration 0 waits for it and issues
   tiles 1..STAGES-2). Bits 60 (D1F), 61 (hidden-sort decode full), 62 (decode-sliding FX 3-stage). Local: D1F / sliding lose; HS
   within noise.
5. heads=dp verify-full fix (v561, Python only): attn8q / attn8v / BALQ bits only for hkv == 2 (1-CTA clusters at ngrp 8 overflow
   attn8q's shared memory -> unchecked launch failure).
6. BALQ16 = Q_BAL_BATCHES = (16, 32) (existing option): local real v16f -1.0..-1.9 us.
H200 verdicts (tonight) decide which of 2, 3, 4, 6 ship; only H200 winners >= 0.5 us will be sent as ports.
