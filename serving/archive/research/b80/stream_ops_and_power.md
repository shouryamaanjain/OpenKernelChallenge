# Batch 80 job C: CUDA stream memory operations on Hopper; SM clock vs busy SMs at the power cap

**Sources:** a helper's web and source read, generic queries only. Downloads are in `research/b80/web/`.

**Labels:**
- **[doc]** NVIDIA documentation or headers;
- **[code]** shipping source code;
- **[meas]** someone's measurement;
- **[inf]** inference.

**Local** means this H100 SXM (driver 595.91.07, CUDA 13.2 driver API): device attributes read by the helper with a
read-only attribute query (`research/b80/scripts/memop_attrs.py`), no workload.

## 1. Stream memory operations (`cuStreamWaitValue32/64`, `cuStreamWriteValue32/64`, `cuStreamBatchMemOp`)

### Availability on Hopper, CUDA 12 / 13 era

**On by default since CUDA 11.7 (V2 API):**
- 11.6.1 docs: "The whole set of operations is disabled by default", enabled with `NVreg_EnableStreamMemOPs=1`.
  [doc]
- 11.7 docs: "The V1 API is disabled by default" but "The V2 APIs are available by default on all platforms". [doc]
- The CUDA 13.2 `cuda.h` maps the plain names to `_v2` (`#define cuStreamWaitValue32
  __CUDA_API_PTSZ(cuStreamWaitValue32_v2)`, lines 176-180). [doc]
- Local: `EnableStreamMemOPs: 0`, V1 attributes (92 / 93 / 94) = 0, `CAN_USE_64_BIT_STREAM_MEM_OPS` (122) = 1,
  `CAN_USE_STREAM_WAIT_VALUE_NOR` (123) = 1. So **V2 works here without the module parameter**. [meas]

**Trap: looking the symbol up by name can give V1.**
- On a DGX H100 (CUDA 12.8, driver 550), `cuStreamWriteValue32` fetched by name returned `CUDA_ERROR_NOT_SUPPORTED`
  (NVIDIA/Fuser#3907; pytorch#154073). [meas]
- The fix is to load it through `cudaGetDriverEntryPoint` (Fuser PR 4197). NCCL uses `LOAD_SYM(cuStreamBatchMemOp,
  11070, 1)`. [code]
- Our IPC / tensor-map code already uses `cudaGetDriverEntryPointByVersion` for `cuTensorMapEncodeTiled`. The same
  pattern applies.

**Flags** (`cuda.h` 13.2) [doc]:
- **Wait:** GEQ = 0 (default; cyclic `(int32_t)(*addr - value) >= 0`), EQ = 1, AND = 2, NOR = 3, FLUSH = 1<<30.
  FLUSH: "if a remote write operation is guaranteed to have reached the device before the wait can be satisfied, that
  write is guaranteed to be visible to downstream device work".
- **Write:** "Normally … will provide a memory fence before the write, which has similar semantics to
  __threadfence_system() but is scoped to the stream". `NO_MEMORY_BARRIER` "is not supported in the v2 API", so V2
  writes are always fenced. PyTorch relies on this ("cuStreamWriteValue32 issues a system level fence before the
  write").
- **Batch:** BARRIER, FLUSH_REMOTE_WRITES, ATOMIC_REDUCTION (13.2 only); count < 256.
- **FLUSH availability:** it needs `CAN_FLUSH_REMOTE_WRITES` (98). Local value 0. vLLM#65896: "x86 hosts don't support
  `CU_STREAM_WAIT_VALUE_FLUSH` … rely on NVLink ordering". [meas / code]

### Runtime API and CUDA graphs

**No runtime-API equivalent** in the CUDA 13.5 runtime docs or the 12.8-13.2 headers. Use the driver entry points.
[doc]

**Graphs:**
- `cuGraphAddBatchMemOpNode` exists. [doc]
- Stream capture works in shipping code:
  - NCCL's copy-engine collectives capture `cuStreamBatchMemOp` and reset the flags with write-value ops on every
    replay (`src/ce_coll.cc`);
  - NCCL contrib "pace" patches the captured batch-mem-op node. [code]
- **Pitfall:** values baked in at capture make replayed waits "pass on stale signal values" (Zero-SM NCCL paper,
  arXiv 2611.18075 §III-B). [meas]
- **Pitfall:** NCCL contrib "tide": graph replay was slower than eager batch ops (56 / 124 / 208 us against
  33 / 62 / 96 us). [meas]
- PyTorch async-TP avoids memops under capture; DeepEP asserts its sequence indices do not support capture. [code]

### IPC-mapped and peer memory

**Docs:** "all memory pointers passed … are device pointers". Host memory goes through `cuMemHostGetDevicePointer`;
managed memory is excluded; nothing is said about peer or IPC memory. [doc]

**Shipping code using memops on peer memory:**
- nvFuser writes a peer semaphore opened with `cudaIpcOpenMemHandle` (batch WRITE_VALUE_32) and waits on peers'
  addresses (WAIT_VALUE_32 EQ) (`csrc/multidevice/cuda_p2p.cpp`).
- DeepEP writes WRITE_VALUE_64 to NVLink peers' symmetric addresses and waits locally.
- NCCL tide writes "WRITE_VALUE_64 to the peer-mapped addresses (the GPU front end writes them; a copy-engine write
  would queue behind a running scatter)". [code]

**Conflicting claim:** the Zero-SM NCCL paper (GB200 / B200, driver 580) says "a stream memory operation cannot target
memory on a remote GPU". NCCL core's copy-engine collectives write remote flags with 4-byte `cudaMemcpyAsync` and wait
only locally. [meas / code] This may be specific to fabric or multicast mappings (I).

**VMM-mapped peer memory:** "invalid argument" on A100 with CUDA 11.8-12.3, "fixed in the driver bundled with CUDA
12.5" (NVIDIA forum, nvshmem thread). [meas] Our outboxes are cudaMalloc + cudaIpc, not VMM.

**Net (I):** waiting locally on a flag that the peer writes is the most-trodden path (DeepEP, NCCL core, nvFuser). A
peer write plus a local wait is safer than waiting on a peer address.

### Latency

**No isolated wait- or write-latency figure is published.** [inf]

**End-to-end bounds (GB200 / B200, Zero-SM NCCL)** [meas]:
- 8 B copy-engine put over NVLink 16.7 us, against 9.7 us for an SM send / recv kernel;
- 1 KiB all-gather on one node 25-29 us (copy engine) against 12-18 us (SM);
- host issue cost per copy-engine all-gather 26-41 us (GB200), 77-86 us (B200).

NCCL tide: "~1 us per descriptor" of host cost. [meas]

### Pitfalls

**Deadlock:** "Improper use … may deadlock" [doc].
- **Lazy module loading:** a pending wait blocks the first kernel load (reproduced on CUDA 13, L4; fixed by
  `CUDA_MODULE_LOADING=EAGER`). [meas] Our engine already sets EAGER under SP (`entrypoints/engine.py`).
- **Implicit synchronization:** a stream blocked in `cuStreamWaitValue32` makes `cuMemAlloc` never complete (NVIDIA
  forum). [meas] Inference: any caching-allocator `cudaMalloc` / `cudaFree` while a wait is pending is a hang risk
  (I). Pre-allocate.

**Hardware queues:** "with the default 8 hardware queues the next call's pushes queue behind the previous … stream
waits". Tide sets `CUDA_DEVICE_MAX_CONNECTIONS=32`. [meas] SGLang sets 8 (`entrypoints/engine.py:1921`). A blocked wait
can hold up unrelated streams that share its queue (I).

**MPS:** one anecdotal GPU-wide freeze with MPS + `cuStreamWaitValue32`. [meas, anecdotal]

**What this means for `research/b79/pull_all.md`:** stream memops are usable on Hopper today (V2, entry-point lookup).
The robust pattern is a peer `WriteValue64` to the reader's local flag plus a local `WaitValue64 GEQ`. Two cheap rig
tests would settle the open points:
1. Two processes on this H100: one writes a flag in IPC memory with `cuStreamWriteValue64`, the other waits and then
   stamps `%globaltimer`. This gives the wait-to-resume latency and confirms the IPC mapping works.
2. The same with a caching-allocator call issued while the wait is pending, to confirm the hang hazard.

## 2. SM clock vs busy SMs at the 700 W cap

### What is measured (no source measures SM clock against the number of busy SMs on H100) [meas]

- **GH200, BF16 GEMM:** about 574-600 TF at ~580 W against 750-800 TF at 900 W; SW_POWER_CAP (0x4) active ~14% of the
  time (public gist). Hopper GEMM is power-limited.
- **H100, 16,384³ BF16 GEMM:** clock "~1,201 MHz and ~1,558 MHz" (mean 1,352 MHz, Nsight 1 kHz samples; arXiv
  2605.20799). This matches our stage replica (1.32-1.50 GHz under the ring, 1.75 GHz for wgmma alone).
- **Data dependence:** zero inputs draw less power and run faster. A100: 295 against 257 TF for zeros against randn.
  H100 / H200 DGEMM: up to 100 W difference between random and constant data (arXiv 2604.11391). Synthetic
  power tests must use real-like data.
- **GEMM throughput against compute SMs:** Weave (4x H100 SXM) shows a figure, "sub-linear under power and L2 cache
  constraints" (arXiv 2609.21483), with no numbers. ParallelKittens claims linear scaling.
- **Overlap triggers frequency scaling:** DWDP (GB200), clock ×0.798 and time ×1.226 in short overlaps, power 114% of
  TDP. H100 overlap studies: slowdowns of 2.3-7.25%, peak 19.2%, "up to 25% higher peak power" (arXiv 2507.03114).
- **Decode is below the cap:** ~50-60% of TDP against 75-100% for prefill (summary of arXiv 2604.10852, not read in
  full).

### Inference: how many SMs are free at the cap

- At a fixed cap, throughput ≈ (P_cap − P_uncore) / E_op, and E_op grows with V² as the clock rises.
- Giving away SMs therefore raises the clock of the rest, but only partly recovers the loss. **Example (I):** −16 of
  132 SMs (−12%) might buy +4-7% clock, recovering a third to half. That is not free.
- Below the cap (decode) nothing is recovered: the clock is already at max.
- **This must be measured locally.**

### Fields and commands to test it on the H100 (checked against the local driver, NVML and DCGM 4.8.0)

**nvidia-smi:**
```
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.max.sm,power.draw.instant,enforced.power.limit,clocks_event_reasons.active,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_slowdown --format=csv,nounits -lms 100
```
- `power.draw` is a 1 s average on Ampere and newer.
- `.instant` covers a 25 ms window of every 100 ms on H100 (arXiv 2312.02741).
- The old `clocks_throttle_reasons.*` names still work.

**Event-reason mask** (`nvml.h`): 0x1 GpuIdle, 0x2 ApplicationsClocksSetting, **0x4 SwPowerCap**, 0x8 HwSlowdown,
0x10 SyncBoost, 0x20 SwThermalSlowdown, 0x40 HwThermalSlowdown, 0x80 HwPowerBrakeSlowdown, 0x100 DisplayClockSetting.

**DCGM:**
```
dcgmi dmon -e 100,112,155,157,164,240,1420,1002,1004,1014 -d 100
```
| Field | Meaning |
|---|---|
| 100 | SM clock |
| 112 | clocks event reasons |
| 155 / 157 | power / instant power |
| 164 | enforced limit |
| 240 | power violation |
| 1420 | ns in SW power cap |
| 1002 | SM active |
| 1004 | tensor active |
| 1014 | HMMA |

**Nsight Compute locks clocks by default** (`--clock-control` = boost). Use `--clock-control none` to see power-limited
clocks.

### A local experiment with our expert kernel (design)

**How to restrict SMs, any of:**
- the kernel's own grid (`num_blocks`, normally the SM count: run 132 / 120 / 108 / 96 CTAs);
- `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`;
- green contexts.

**Run:** the 16K-row route-row call on recorded routing (real-like data), sustained 3 s per setting, logging the
nvidia-smi line above. **Read:** clock, power, and the 0x4 bit against time per call.

**Free SMs** = the count at which time per call stays within ~1% of the full grid. If none, giving SMs to copies or
collectives costs proportionally less than their share, but still costs.
