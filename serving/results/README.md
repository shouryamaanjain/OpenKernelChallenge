# Results

`submissions.csv`: every serving-track judge run of this team (38: 10 scored submissions, 28 checks), sorted by time.
Times are the judge's `created_at`, UTC, to the second.

- `kind`: `submit` = scored run (all four loads), `check` = unscored run at one load.
- `file`: the patch file, matched by the sha256 the judge recorded (`patch_sha256`).
- `speedup`: the score of a scored run (geometric mean of the four per-load ratios); blank for checks, the crashed run and the duplicate.
- `passed`: the judge's own verdict. One scored run (`e9e77289`) is `true` with a score although its memory read +13.5 GB over
  stock against the +2 GB rule; see the note column and the README's integrity section.
- `users`, `memory_over_stock_gb`, `startup_s`, `ratio_1..32` (per-load ratios of a scored run), `tok_s_per_gpu`, `acceptance`
  (tokens per verify step), `decode_tok_s_per_user_p50`, `ttft_*`, `decode_kl`, `matching_prefix`, `agreement_*`: the run's own
  readings, per load in the order of `users`. `flags`: the launch flags as the judge resolved them (`--no name` drops a judge flag).

`judge/scored/` and `judge/checks/`: the judge's result JSON (without its start and finish times) and its text summary for
every run (the infra-error check and the duplicate have a JSON without a result), plus `judge-<id8>.startup.log`, the
server's startup log as the judge returned it
(truncated by the judge to its first ~8 KB and last ~24 KB), where we saved it.
