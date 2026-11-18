# Pipelined SP pass: every blocking operation (tree wt-pl9q9, diff cc88331d)

Flags: `--layernorm-sp-pipeline-pull --layernorm-sp-pipeline-part-tokens 16384 --layernorm-sp-lend-experts`,
passes of up to 49,152 rows. Real cut logic at these flags (checked for every size 1..49,152, `cuts_check.py`):
1 part below 20,480 rows, 2 parts for 20,480..36,863, 3 parts for 36,864..49,152; parts 16,384 rows except a
last part of 4,096..20,479 rows. Outbox capacity = 2 x 20,480 x 8,192 B: every exchange of a pipelined pass fits
(largest = a part's [rows, 8192] bf16 partial; taps shard 5 x 8192 x rows/8), so NO exchange of a pipelined pass
takes the NCCL `_exchange()` path. NCCL is used only by unsplit (1-part) passes and outside the pass (logits).

## Per rank: one process, threads = parts (part 0 on the scheduler thread), ONE shared compute ("main") stream,
one exchange stream per part (`_part_streams`), one side stream per MoE layer, lending `readback` and `pull` streams.

### Host-side waits
| # | Wait | Who waits | Posted by | Timeout |
|---|------|-----------|-----------|---------|
| H1 | `Pipeline._turns[p].acquire()` (threading.Semaphore) | part p's thread: at start (`_run_part`, p>0) and inside `hand_over` | `hand_over` of the part before it in round robin, or `_finish` of a part that ends | none |
| H2 | spin `while (_recorded[:, p] < sent).any()` on a shared memmap of int64 counts (`PullTransport.exchange`) | the part holding the baton, after its own hand-over returned | every rank: `_recorded[rank, p] = sent` right after enqueueing its event record | `_PEER_TIMEOUT_S` = 300 s -> RuntimeError |
| H3 | `torch.cuda.synchronize()` in `trim_cache()` (start of every all-gather when reserved > bound) and in the first `bound_pass_memory()` | baton holder | the rank's own GPU queues | none |
| H4 | `.cpu()` of the route counts in `read_counts` (readback stream, behind the histogram event recorded on main) | baton holder, every MoE layer that lends (part rows >= 5,120) | own GPU | none |
| H5 | `Thread.join` of the part threads in `Pipeline.run` | scheduler thread after part 0 ends | part threads ending | none |

### GPU-side waits (enqueued, never block the host)
G1 `side_p.wait_stream(main)` at each exchange; G2 `side_p.wait_event(posted[peer][p][slot])` (CUDA IPC event,
captured at call time = record #`sent`, because the call happens only after H2 saw the peer's count); G3
`main.wait_event(arrived)` (main waits for the part's copies); G4 MoE `side.wait_stream(main)` /
`main.wait_stream(side)`; G5 lending `pull.wait_stream(main)`, `main.wait_event(pulled)`, `readback.wait_event(ready)`.

### One exchange k (= `_sent[p]` after increment) of part p on rank r
1. G1; [main] payload -> outbox[r][p][k % 2] (skipped when produced in place via `partial_out`/`next_outbox`);
   [main] record `posted[r][p][k % 2]`; host `_recorded[r, p] = k`.
2. `pipeline.hand_over()`: save state, `_current = next`, release next, H1 on own semaphore; restore state.
3. H2 until all ranks recorded k for part p.
4. [side_p] for step 1..W-1: G2 on peer (r+step)%W, copy its slot slice into `into`; record `arrived`; [main] G3.
Slot reuse is safe because rank r rewrites slot k%2 (exchange k+2) only after its H2 of exchange k+1, and every
peer recorded k+1 on its main stream after its main waited (G3) for its copies of exchange k.

### Order per part (MoE layer x 62, all Muse layers are MoE) -- 5 exchanges a layer, 2 at the part's end
`keep_order(L)` (H1 hand-overs while an earlier running part has not reached L) -> AG qkv input -> attention
(KV store, then reads keys of the earlier parts at L) -> RS o_proj (partial written into the outbox) -> router on the
layer's side stream -> AG routes + route histogram (lending) -> pre-expert projection -> AG expert input -> H4 ->
`plan_loans` -> pull borrowed weights (pull stream) -> experts kernel into the outbox -> RS experts. End of part:
AG hidden rows into the pass output, AG taps (DFlash), `_finish`.
Turns: round robin over admitted running parts. With 3 parts, part 1 is admitted at part 0's 2nd hand-over and
part 2 at its 3rd (`_admitted`); a part that ends admits everyone. The schedule is a deterministic function of the
call sequence (no timing, no rank-local data), so every rank runs the same (part, exchange) sequence.
State moved at each hand-over: `_sp_state.num_tokens`, attention backend `forward_metadata`.

### Failure paths
* Exception in a part's body (only the baton holder runs): `_failure` set, `_finish` passes the baton on; parts
  waiting in H1 raise `_PartAbandoned` (or skip their body), all unwind; `run()` joins and re-raises on the
  scheduler thread; `run_pipelined` clears `_pipeline`. The scheduler's `except Exception` logs "Scheduler hit an
  exception" and sends SIGQUIT to the server's parent (scheduler.py:6370-6373) -> the server dies.
* Peers: their GPU work only waits on events already recorded, so it drains; their host spins in H2 at that
  part's next exchange until 300 s, then RuntimeError -> same scheduler path (unless SIGQUIT killed them first).
* `Thread.start()` failing for the second worker of a 3-part pass: run() raises before part 0 starts; worker 1
  stays blocked in H1 forever (no failure published, nobody releases it) -- found by Astra.
* No path re-enters a pipelined pass after a failure (the process dies), so stale `_sent` / counts never matter.
