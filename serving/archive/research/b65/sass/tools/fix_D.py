# D: the staging sentinel test of the combine as 2 integer ops per word (exact: a halfword is 0xFFFF iff the
# halfword of ~w is 0; the borrow-based zero test is exact for "any halfword"), OR-ed over the 8 words
rep('''// Lane r's entry of token t's row list (route rows).''','''// Any 0xFFFF halfword in a lane's 32 B of z (has_sent4 of both halves, as one OR of per-word flags): a halfword h is
// 0xFFFF iff ~h is 0, and (x - 0x00010001) & ~x & 0x80008000 is nonzero iff some halfword of x is 0 (x = ~w).
__device__ __forceinline__ uint32_t sent_bits(uint32_t w) {
  return (~w - 0x00010001u) & w & 0x80008000u;
}
__device__ __forceinline__ bool has_sent8(const uint4& a, const uint4& b) {
  return ((sent_bits(a.x) | sent_bits(a.y) | sent_bits(a.z) | sent_bits(a.w)) |
          (sent_bits(b.x) | sent_bits(b.y) | sent_bits(b.z) | sent_bits(b.w))) != 0u;
}

// Lane r's entry of token t's row list (route rows).''')
rep('''__any_sync(FULL, has_sent4(z0) | has_sent4(z1))''','''__any_sync(FULL, has_sent8(z0, z1))''')
