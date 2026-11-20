# Public scan, Oct 27 2026 (~17:40 UTC)

**Bottom line:** the most useful public source is **chenwainuo/okc**: it beats us on four shapes, and its full source and judge profiles are public.

## 1. chenwainuo/okc (Apache-2.0), https://github.com/chenwainuo/okc
- **Files:** source and profiles in `results/proj-rsi/releases/pw45-v1-835acb90b47b/`; design notes in `handover_folder/04-07,10` and `proj_rsi/audits/`.
- **Where it beats us** (judge µs; ratio = their speedup over ours):

| shape | pw45 | v82 | v87 | ratio vs v87 |
|---|---|---|---|---|
| qkv m=128 | **12.75** | 14.67 | 15.23 | 1.136 |
| pooler m=128 | **18.29** | 20.17 | 19.89 | 1.110 |
| qkv m=32 | **10.36** | 11.45 | 11.18 | 1.047 |
| router m=1 | **3.76** | 4.06 | 4.02 | 1.089 |

  Matching these four shapes would add about 1.2%. On every other shape we are equal or faster.

**Techniques:**
- **m=128, the `rq` kernel:**
  - Swap-AB: each CTA owns 128 W rows and all tokens; two math warpgroups run register-A wgmma, decoding the 12-bit pack in registers (about 0.9 ALU ops per weight).
  - x is the shared-memory B operand, loaded by 2D TMA (box NT×64, 128B swizzle).
  - Split-K over a one-wave grid: pooler 32×KS4 = 128 CTAs, qkv 18×KS7 = 126.
  - A producer warpgroup issues W bulk copies and x TMA loads separately: one merged full barrier per slot, k64 stages, 5-deep ring.
  - The kernel zeroes its own output (no memset node). Escape lists load before the weight stream; walking them costs 2.16 µs.
- **m=16/32, `rq` with NT=16/32:** EARLY variant (the producer thread initialises barriers and issues the first ST stages); HALF variant (64 rows, one warpgroup). Used for qkv m=16 and all four BF16 layers at m=32.
- **Router:** m=1 ("rr6") is one row per CTA (256 CTAs × 1024 threads) on raw FP32 weights, 2 float4 loads per thread, warp-shuffle and shared-memory reduction. m=128/256 ("rtk") uses one TMA warp, one math warpgroup and one zeroing warp.
- **m=256 and o m=128:** pinned cuBLASLt (nvjet), as ours. They found `rq` 0-3 µs behind cuBLAS at m=256.

**Precision risk:** the `rq` epilogue combines split-K partials with `cp.reduce.async.bulk.tensor` **BF16 add** into the output: 2-7 BF16 roundings per output, in nondeterministic order. It passes the checks, but it is lower precision than cuBLAS's FP32 split-K reduction. Copy the stream and mainloop design, not this epilogue; an FP32 reduction will give back part of the gain.

## 2. vjeux/okc-2026 (Apache-2.0), https://github.com/vjeux/okc-2026
- **Format:** 12-bit, a raw low byte plus a 4-bit code (sign + 3-bit offset into a per-matrix 8-value exponent window). Escapes are corrected exactly by adding x[:,k]·(w−ŵ) in FP32.
- **m≤32:** swap-AB `mma.sync`, x tiles by TMA, 2-3 CTA clusters summing through distributed shared memory.
- **qkv m=128:** wgmma on 36 row blocks × 3 K-thirds; they claim cuBLAS **16.4 → 14.0 µs**.
- **Router:** m=1 is an FP32 GEMV; m≥9 is BF16 hi|lo concatenated along K. No per-shape table published.

## 3. Guild forum, https://guild.1nterface.ai (/t/5, /t/18, /t/37, /t/93)
No code, only measurements:
- prateekm1007's split-K BF16 GEMM lost to nvjet on all six m=128/256 shapes.
- H200 judge ceilings: bulk copy 4.42-4.49 TB/s; LDG.128 4.39-4.44 TB/s; SM clock 1.70-1.79 GHz under load (about 900 TF/s); cold-L2 stream ≈ 1.9 µs + bytes/4.64 TB/s; 18 KB stages of 4 copies reach 4.42 TB/s, 9 KB stages of 16 copies only 1.64 TB/s.

## 4. The two known repos
- **NathenFernandes/muse-bf16-proj:** no commits since Oct 24 20:30.
- **lee101/openkernels:** last bf16 commit Oct 26 01:47 (v23, "loses to cuBLASLt on H100, unbuilt").

## 5. Everything else

## 12-bit format: nothing contradicts it
- **chenwainuo codec E** (pair Huffman, 10.8 bits): issue-bound; pooler m=1 took 27.8 µs against 17.95.
- **11-bit with a 2-bit window:** needs 1.2-2.1% escapes, about 11.2-11.7 bits all-in.
- **Hopper inline compression** (`CU_MEM_ALLOCATION_COMP_GENERIC`): no read reduction on native BF16, byte-plane or sign-low layouts; only all-zero data compressed.
- **bra1ndump**, a 12.5-bit block format: 41 µs against 19-20 µs uncompressed.
- **bf16_huffman_infer** (DFloat11-style, not challenge code): 80-90% of BF16 speed.
