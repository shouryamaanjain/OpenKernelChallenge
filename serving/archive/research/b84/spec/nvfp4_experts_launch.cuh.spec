@@ 114-124
/// \brief Weighted sum of the post-normed outputs of this rank's routed NVFP4 experts, for calls of several
/// launches: a launch is filled with local routes (one row each), not with tokens. Operands as in the Python op and
/// ExpertOperands; route_table: int32 scratch of RouteTable::ints(T); num_blocks: the device's SM count.

@@ 195-205
/// \brief Weighted sum of the post-normed outputs of this rank's routed NVFP4 experts (operands as in the Python op
/// and ExpertOperands; num_blocks: the device's SM count); calls larger than this build takes use the route-row build.

@@ 29-30
// Checks the operands and fills what every launch of a call shares; maps: [4] tensor maps (two banks x normal, wide).
