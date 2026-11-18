FIXES = [
    (
        "python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts.cuh",
        "// This CTA's A range in phase ph: even A + snake-order W cost over CTAs; sets S.rready[ph].\n",
        "// This CTA's A range in phase ph: A + snake-order W cost about equal over CTAs; sets S.rready[ph].\n",
        "d: 'even A + W cost' parses as an even A split; the A range is sized so A plus W cost is equal per CTA",
    ),
    (
        "python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts_routes.cuh",
        "// row there = its expert's first row + the expert's routes in earlier tokens (stable sort). A token's ids are distinct.\n",
        "// row there = its expert's first row + its routes in earlier tokens there (stable sort). A token's ids are distinct.\n",
        "a: first row + routes in ALL earlier tokens overshoots; old text: the launch's earlier tokens (call-wide count is offset by expert_first)",
    ),
    (
        "python/sglang/kernels/jit/csrc/muse_spark/expert_lending.cuh",
        "/// \\brief A rank's loans: routes to `expert` of rows with row % kSplitUnits < `split` move; unused: no route's id.\n",
        "/// \\brief A rank's loans: routes to `expert` of rows with row % kSplitUnits < `split` move; unused: an id no route has.\n",
        "d: 'no route's id' can read as 'no id' (e.g. -1 / kNotLocal); padding must be an id no route has (ops pads -2)",
    ),
    (
        "python/sglang/kernels/jit/csrc/muse_spark/verify_attention.cuh",
        "  // ---- merge owned rows: cluster, then (K > 1) all clusters\n",
        "  // ---- merge owned rows: cluster, then (K > 1) the request's clusters\n",
        "a: the K > 1 merge is over the K clusters of this (request, KV group) only, not all clusters",
    ),
]
