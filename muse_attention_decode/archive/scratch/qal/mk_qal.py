# v519 = v507 + attn8q AL option (host bit 54, Q_AL): the cluster-merge receive buffer (RX) aliased into the ring (DSMEM pushes
# wait at a cluster barrier whose arrive moves behind every thread's loop), freeing ~34 KB -> ring of QSN = 11 slots (vs 9).
import sys
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v507.py").read()
def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:100])
    src = src.replace(old, new)
K0 = "template <int CREG, int CC = 0, int E2 = 0, int RC = 0, int QPDT = QPD>   // QPDT"
i0 = src.index(K0)
i1 = src.index("\n}\n", i0)
body = src[i0:i1]
def brep(old, new, cnt=1):
    global body
    n = body.count(old)
    assert n == cnt, (n, old[:100])
    body = body.replace(old, new)
brep("template <int CREG, int CC = 0, int E2 = 0, int RC = 0, int QPDT = QPD>   // QPDT",
     "template <int CREG, int CC = 0, int E2 = 0, int RC = 0, int QPDT = QPD, int QSN = QS, bool AL = false>   // QSN: ring slots; AL: RX aliased into the ring; QPDT")
brep("__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {\n",
     "__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {\n  constexpr int QS = QSN;   // (shadows the namespace-scope ring size)\n")
brep("  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);               // [2C][nmine_max][PSTR_H]",
     "  float* RX = AL ? reinterpret_cast<float*>(ring) : reinterpret_cast<float*>(kvstg + NKV * 128);   // [2C][nmine_max][PSTR_H]; AL: in the ring")

brep("    cluster_wait();\n    const uint32_t rx_base = smem_u32(RX);\n",
     "    if constexpr (AL) asm volatile(\"barrier.cluster.wait.acquire.aligned;\\nbarrier.cluster.arrive.release.aligned;\\n\" ::: \"memory\");   // phase 0 done; phase 1: this warpgroup is done with the ring\n    cluster_wait();\n    if constexpr (AL) asm volatile(\"\" : \"+l\"(RX));   // opaque: no RX address math hoisted into the loop\n    const uint32_t rx_base = smem_u32(RX);\n")
brep("    cp_wait<0>();\n    named_bar(14, NTQ);   // re-grow only after every consumer grew its registers (else a deadlock)\n",
     "    cp_wait<0>();\n    // AL: the gatherer is done with the ring; arrive BEFORE the re-grow (which waits for the consumers' shrink after their pushes)\n    if constexpr (AL) asm volatile(\"barrier.cluster.wait.acquire.aligned;\\nbarrier.cluster.arrive.release.aligned;\\n\" ::: \"memory\");\n    named_bar(14, NTQ);   // re-grow only after every consumer grew its registers (else a deadlock)\n")
brep("  if (is_gather) cluster_wait();\n", "  if (is_gather) cluster_wait();\n  if constexpr (AL) asm volatile(\"\" : \"+l\"(RX));\n")
src = src[:i0] + body + src[i1:]
# host: attn8q instance with AL (bit 54) and its smem without RX
rep("""      auto kq = rc == 2 ? (e2 == 1 ? attn8q_kernel<104, 0, 1, 2> : e2 == 2 ? attn8q_kernel<104, 0, 2, 2> : attn8q_kernel<104, 0, 0, 2>) :""",
    """      if (((pt_prefetch >> 54) & 1) && !e2 && !rc && !(pt_prefetch & 131072) && ((pt_prefetch >> 34) & 3) == 0) {   // Q_AL: RX in the ring, 11 slots
        constexpr int QSA = 11;
        const size_t smema = QSA * QSLOT + 4 * VT_BYTES + 2 * QSA * TILE * 4 + QPL * 2 * 64 * 64 + 8 * 64 * 4 + 8 * 256 + (2 * QSA + 2) * 8 + 64 + 128
                             + nmine * 128 + 32 * 128;
        cfg.dynamicSmemBytes = smema;
        auto ka = attn8q_kernel<104, 0, 0, 0, QPD, QSA, true>;
        cudaFuncSetAttribute(ka, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smema);
        cudaFuncSetAttribute(ka, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        cudaLaunchKernelEx(&cfg, ka, p, (int)chunk);
        return;
      }
      auto kq = rc == 2 ? (e2 == 1 ? attn8q_kernel<104, 0, 1, 2> : e2 == 2 ? attn8q_kernel<104, 0, 2, 2> : attn8q_kernel<104, 0, 0, 2>) :""")
rep("Q_QPD = 5                # attn8q gather prefetch distance",
    "Q_AL = True              # attn8q (non-BALQ verify full): cluster-merge receive buffer aliased into the ring -> 11 ring slots (bit 54)\nQ_QPD = 5                # attn8q gather prefetch distance")
rep("""                  | (((1 if Q_QPD == 6 else 2 if Q_QPD == 7 else 3 if Q_QPD == 4 else 0) << 34) if (length == 8 and not cfg["window"] and batch in SPLITPROD_BATCHES) else 0)""",
    """                  | (((1 if Q_QPD == 6 else 2 if Q_QPD == 7 else 3 if Q_QPD == 4 else 0) << 34) if (length == 8 and not cfg["window"] and batch in SPLITPROD_BATCHES) else 0)
                  | ((1 << 54) if (Q_AL and length == 8 and not cfg["window"] and batch in SPLITPROD_BATCHES) else 0)""")
rep('load_inline("muse_attn_v507"', 'load_inline("muse_attn_v519"')
open("/home/ubuntu/okc-work/muse_attention_decode/sub_v519.py", "w").write(src)
print("ok", len(src))
