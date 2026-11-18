# b108: stress harness of the pipelined-pass protocol (helper's report, returned as text; saved by the main thread Nov 18 21:12 UTC)

**NO protocol hang found in 8,378 passes (5,061 of them three-part), no wrong-data reads; an exhaustive host-level
check of 2,016 turn-taking structures also came back clean.** Real protocol code (from `wt-pl9q9`, unchanged except
four constants) against a mocked GPU; not GPU proof (CUDA driver, caching allocator, real kernels not modelled).

## What ran
- Real code: `layernorm_sp_pipeline.py` whole; from `layernorm_sp.py` 25 functions, 1 class, 12 module variables
  byte for byte (`_exchange`, `_pulls`, `partial_out`, `keep_part_order`, all-gather / reduce-scatter paths,
  `pipeline_cuts`, `prepare_pull_transport`, `run_pipelined`, `bound_pass_memory`, `trim_cache`);
  `muse_spark_expert_lending.py` whole.
- Changes: `_MIN_PART_TOKENS` 64 (rows scaled by 1/64), `_PULL_MIN_RATE` 1.0, `threading` wrapped with random delays
  around every semaphore operation, `_PEER_TIMEOUT_S` 10 s in the fault runs only (300 s on the judge).
- Ranks are real processes (4 or 8): the real busy-wait on the shared count file, real semaphores, real part threads.
- GPU mock (`simtorch.py`): each stream an in-order queue with its own thread; event record / stream wait semantics as
  CUDA's; interprocess events and outboxes in /dev/shm; `.cpu()` and `synchronize()` block the host; NCCL collectives
  as a rendezvous of all ranks. Heavy-tailed random delays, different per rank, around every record, wait, semaphore
  operation, count write and simulated GPU op.
- The model's call sequence per layer and part is transcribed from `muse_spark.py` (keep_part_order, qkv gather,
  attention with a KV-order check, o_proj partial into the outbox + reduce-scatter, router on a side stream, routes
  gather + count, expert-input gather, read_counts host sync + plan_loans + run_experts into the outbox, experts
  reduce-scatter; hidden rows and taps gathered at the end of a part). Passes under 20,480 real rows run unsplit.
- Data checks at the consumer: every gathered slice matches the sender's (pass, part, layer, kind, row) pattern;
  every reduce-scatter output matches the sum; pass outputs; borrowed expert weights; KV order between parts; each
  interprocess event recorded in order on one stream; hand-over state belongs to the right part.
- Negative controls, all caught: one outbox slot instead of two (1,917 wrong-data reports in 20 passes), skipped
  busy-wait (2,417), reversed KV check (480), one rank skipping one exchange (hang flagged within 10 s with stacks).
- Real cut logic at the flags in `PROTOCOL.md` (`cuts_check.py`, every size 1..49,152): 1 part below 20,480 rows,
  2 parts from 20,480 to 36,863, 3 parts from 36,864 to 49,152; the largest padded part is 20,480 rows = the outbox
  capacity; no pipelined exchange falls back to NCCL.

## Results: 0 hangs, 0 wrong data, 0 exceptions in every configuration
8 ranks: mixed sizes 797 passes (260 / 206 / 331 by parts); three parts only 326; one-part then three-part 349; one
rank 10x slower 141; back to back with device syncs 292; parts finishing before the next starts 738; overlap scheduler
258; 62 layers 37; host stalls to ~75 ms 123; GPU ops to ~37 ms 300; rare 0.5-2 s stalls holding the turn 443.
4 ranks: mixed 1,227; one-part then three-part 451; back to back 425; one rank 10x slower 212; parts finishing early
923; device sync at every gather 289; host-heavy 237; GPU-heavy 375; overlap scheduler 435.
Totals: 3,804 passes on 8 ranks (2,417 three-part), 4,574 on 4 ranks; ~4 million checked exchanges, ~500,000 loans.
Exhaustive turn-taking check (`schedule_check.py`, real `Pipeline` class; parts 1-8, layers 0-12 and 62, 1-6 exchanges
per layer, 0-2 at the end of a part): no deadlock or livelock; attention order between parts holds; the turn order is
identical with and without delays (it depends only on the call sequence, so every rank runs the same one);
`keep_order` never had to hold in the real layer structure.

## Fault injection (peer timeout scaled to 10 s)
- One rank raises inside a part (any part, first / middle / last layer): its pipeline unwinds at once, no leaked
  threads; every peer raises `RuntimeError: SP pipeline: exchange N of part p` at its next exchange of that part at the
  timeout (300 s on the judge); nobody is stuck elsewhere. On the judge the raising rank's scheduler catches it
  (`scheduler.py:6370`) and sends SIGQUIT to the parent, which kills the process tree: a crash within seconds, not a
  hang. The run is lost either way.
- All ranks raise at the same point: all unwind at once.
- `Thread.start()` fails for the second worker (Astra's finding): the rank raises at once, worker 1 stays blocked;
  peers time out at 300 s; crash, not hang.
- One rank falls back to the unsplit path (Astra's finding 2; needs a rank-local failure in `split_extend_batch`): the
  only real stall reproduced: that rank's host waits in `read_counts` behind an NCCL all-gather nobody joins; peers
  time out at 300 s and crash the server; the scheduler watchdog (300 s) would also fire. Same with 2 or 3 parts.

## Limits
Not modelled: whether a peer that sees the count also sees the interprocess event's record (assumed by the protocol;
two-part passes ran valid on the judge on the same mechanism); allocator block reuse across streams; real kernel
durations and NVLink contention; the drafter and logits beyond a rendezvous. A single rank stalling over 300 s inside
a pass (for example a first-use JIT compile on one rank) becomes a crash through the peer timeout.
**Nothing found needs 3 parts or 8 ranks: no flag change suggested.**

Files: `PROTOCOL.md`, `harness.py`, `simtorch.py`, `campaign.py`, `schedule_check.py`, `cuts_check.py`,
`aggregate.py`, `results/`.
