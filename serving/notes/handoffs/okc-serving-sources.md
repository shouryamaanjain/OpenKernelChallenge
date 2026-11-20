---
name: okc-serving-sources
description: "Where to read authoritative OKC serving-track rules, updates and judge config (site is a JS SPA)"
metadata:
  node_type: memory
  type: reference
  originSessionId: 7258f3d6-7a8e-4b30-9db4-9de2eed0209c
  modified: 2026-11-10T05:40:11.052Z
---

openkernelchallenge.dev is a single-page app: WebFetch on `/`, `/rules`, `/updates` returns only the page title. Use these instead:

- `https://openkernelchallenge.dev/llms.txt` - plain-text rules, latest updates/announcements, CLI + HTTP API docs, prizes. Fetch with curl.
- `https://openkernelchallenge.dev/api/v1/serving` (public, no token) - base commit + image digest, patch rules incl. forbidden words, the ladder (concurrency / reps / conversations per slot), check-run plan, the judge's exact launch env + args, track open/close times, priority group.
- `https://openkernelchallenge.dev/api/v1/serving/leaderboard` - hidden until the track ends.
- `okc serve status [job] --json`, `okc serve jobs --json` - our own runs and scores. `okc api` prints the endpoint list.
- Local copies written by `okc serve init`: `/home/ubuntu/okc-work/serving/RULES.md` (short version; also lists the code entry points).
- In-tree analogue of the hidden workload: `python/sglang/benchmark/serving.py` with `--dataset-name agentic-trace` (`benchmark/datasets/agentic_trace.py`, default 220 output tokens/turn, multi-turn replay feeding the server's real reply back as history).
- Deployment the judge config derives from: `docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx` and the InferenceX H200 recipe in `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx` (id `musespark-fp4-h200-sglang-agentic-dflash`, golden accept length 4.05).

Related: [[okc-serving-track-facts]].
