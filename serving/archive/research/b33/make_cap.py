"""Batch 33: --eplb-max-rebalances (stop after N rebalances that moved experts) against wt-next. Writes
eplb_max_rebalances.diff; cap/ holds the edited copies (wt-next itself is not touched). Run: python3 -I make_cap.py"""
import difflib
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
TREE = HERE.parent.parent / "wt-next"
FILES = {
    "python/sglang/srt/arg_groups/fields/exec_.py": [(
        '''    eplb_min_rebalancing_utilization_threshold: A[
        float,
        "Minimum threshold for GPU average utilization to trigger EPLB rebalancing. Must be in the range [0.0, 1.0].",
    ] = 1.0
''', '''    eplb_min_rebalancing_utilization_threshold: A[
        float,
        "Minimum threshold for GPU average utilization to trigger EPLB rebalancing. Must be in the range [0.0, 1.0].",
    ] = 1.0
    eplb_max_rebalances: A[
        Optional[int],
        "Stop rebalancing (and recording) after this many rebalances that moved experts; the placement then stays. "
        "Default: no limit.",
    ] = None
''')],
    "python/sglang/srt/arg_groups/field_order.py": [(
        '''    "eplb_min_rebalancing_utilization_threshold",
''', '''    "eplb_min_rebalancing_utilization_threshold",
    "eplb_max_rebalances",
''')],
    "python/sglang/srt/eplb/eplb_manager.py": [(
        '''        self._rebalance_num_iterations = get_exec().moe.eplb_rebalance_num_iterations
''', '''        self._rebalance_num_iterations = get_exec().moe.eplb_rebalance_num_iterations
        self._max_rebalances = get_exec().moe.eplb_max_rebalances
        self._rebalances_done = 0
'''), (
        '''    def _entrypoint(self):
        while True:
            for _ in range(self._rebalance_num_iterations):
                yield

            yield from self.rebalance()
''', '''    def _entrypoint(self):
        while self._max_rebalances is None or self._rebalances_done < self._max_rebalances:
            for _ in range(self._rebalance_num_iterations):
                yield

            yield from self.rebalance()
        # Placement frozen: no more recording or dumps on the large passes.
        get_global_expert_distribution_recorder().stop_record()
        while True:
            yield
'''), (
        '''        self._log_rebalance_layout_after_update(update_layer_ids=all_update_layer_ids)
''', '''        if all_update_layer_ids:
            self._rebalances_done += 1
        self._log_rebalance_layout_after_update(update_layer_ids=all_update_layer_ids)
''')],
}
out = []
for rel, edits in FILES.items():
    src = (TREE / rel).read_text()
    new = src
    for old, rep in edits:
        assert new.count(old) == 1, (rel, old[:60])
        new = new.replace(old, rep)
    dst = HERE / "cap" / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(new)
    out += difflib.unified_diff(src.splitlines(True), new.splitlines(True), f"a/{rel}", f"b/{rel}", n=3)
(HERE / "eplb_max_rebalances.diff").write_text("".join(out))
print("wrote eplb_max_rebalances.diff:", sum(1 for l in out if l.startswith("+") and not l.startswith("+++")), "added lines")
