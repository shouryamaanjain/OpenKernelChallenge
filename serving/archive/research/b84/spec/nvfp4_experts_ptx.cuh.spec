@@ 52-53
// support warps: wait with a suspend-time hint, so a waiting thread sleeps instead of taking the consumers' issue slots

@@ 79-80
// weights are read once per call: evict-first keeps activations, token tiles and intermediates in L2

@@ 314-316
// One lane's 8 codes of a k-step -> the 4 A registers (rows g, g+8, g, g+8), scaled, in 8 integer ops: a1 / a2's
// codes sit rotated by 10 / 13, and one multiply spreads a3's into place (three disjoint shifted copies, no carries).

@@ 324-326
// Both rows' scales of a k-step group in one bf16x2 (row g low, g + 8 high), broadcast by HMUL2 operand selectors;
// k16 = 16 is kept opaque so the multiply stays an IMAD (FMA pipe), not a shift + add on the ALU pipe.

@@ 163-164
// wgmma m64nNk16, f32 += bf16 (A: 4 registers per thread) x bf16 (B: shared memory); N / 2 accumulators per thread.
