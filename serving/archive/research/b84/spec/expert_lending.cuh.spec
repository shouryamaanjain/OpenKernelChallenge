@@ 73-78
/// \brief Counts a pass's routes per expert and row unit (row % kSplitUnits); ids outside [0, num_experts) are skipped.

@@ 94-99
/// \brief out = ids with the routes a donor lent away marked not local; out may not alias ids.

@@ 122-130
/// \brief Counts, per block, the rows with a route a borrower takes over. Thread i of block b looks at row
/// b * blockDim.x + i; `muse_spark_borrowed_rows_pack_kernel` runs on the same grid and turns the counts into offsets.

@@ 158-172
/// \brief Packs the rows with a route a borrower takes over, one slot per row, in row order (as pack_borrowed_rows);
/// every slot is written by exactly one thread, the slots past the last taken row shared out over all threads.

@@ 255-256
/// \brief Launches `muse_spark_route_histogram_kernel`; `histogram` must be zero on entry.

@@ 279-281
/// \brief Launches `muse_spark_lent_routes_mask_kernel`; `lent` holds kMaxLent (expert, split) pairs, flat.

@@ 303-306
/// \brief Launches `muse_spark_borrowed_rows_count_kernel` and `muse_spark_borrowed_rows_pack_kernel`; `borrowed`
/// holds kMaxBorrowed (expert, split) pairs, flat.

@@ 1-2
// Route bookkeeping of per-pass expert lending (srt/layers/muse_spark/muse_spark_expert_lending.py).
