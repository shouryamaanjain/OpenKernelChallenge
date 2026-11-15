"""Batch 62: the comment trim of wt-j's uncommitted change, as exact (old -> new) replacements on the frozen files.

Only multi-line comment blocks are condensed (.claude/rules/comment-style.md: a comment-only diff does not touch one-line
comments). Each edit is tagged "change" (a comment the uncommitted change adds or rewrites) or "older" (a comment that
patch-V4 already has, in a file the change touches). Writes trimmed/<path> and trim_wording.txt (old -> new, per edit).
Run: python3 -I trim_edits.py  (then measure.py verifies that the trim is comment/whitespace-only and measures it)
"""
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "work" / "src" / "wt-j-full"
OUT = HERE / "trimmed"
D = "python/sglang/kernels/jit/csrc/muse_spark/"
ROUTES = D + "nvfp4_experts_routes.cuh"
EXPERTS = D + "nvfp4_experts.cuh"

EDITS = [
    # ------------------------------------------------------------------ nvfp4_experts_routes.cuh (all "change")
    (ROUTES, "change",
     "// A token's routes stay in one launch: the next token opens a new launch once this many rows are laid out, so a\n"
     "// launch holds at most LAUNCH_FILL_ROWS - 1 + TOPK = MAXM rows.\n",
     "// A token's routes stay in one launch: the next token opens a new one once this many rows are laid out (<= MAXM rows).\n"),
    (ROUTES, "change",
     "// Tokens a block of the per-token layout kernels takes, one per thread. Arbitrary: small enough that a call\n"
     "// spreads over the device, large enough that the per-chunk prefix stays short.\n",
     "// Tokens per block (one per thread) of the per-token layout kernels. Arbitrary: a call spreads over the device,\n"
     "// the per-chunk prefix stays short.\n"),
    (ROUTES, "change",
     "// The layout of a call's local routes as one row each, by five kernels. With the routes packed without gaps in\n"
     "// (token, slot) order, token t starts at index start[t] (the routes of the tokens before it) and belongs to launch\n"
     "// start[t] / LAUNCH_FILL_ROWS. Inside its launch a route's row is its expert's first row plus the routes of that\n"
     "// expert in the launch's earlier tokens: a stable sort of the launch's routes by expert. A token's expert ids are\n"
     "// distinct.\n",
     "// Five kernels lay out a call's local routes, one row each. Packed in (token, slot) order, token t starts at start[t]\n"
     "// (the local routes of the tokens before it), in launch start[t] / LAUNCH_FILL_ROWS; there a route's row is its\n"
     "// expert's first row plus that expert's routes in the launch's earlier tokens (a stable sort by expert). A token's\n"
     "// expert ids are distinct.\n"),
    (ROUTES, "change",
     "// Runs first (one block per chunk, one thread per token): inside the chunk, every token's start (left in\n"
     "// token_launch) and every local route's count of earlier routes to its expert (left in token_rows); the chunk's\n"
     "// routes per expert; every row marked unused.\n",
     "// Runs first (block per chunk, thread per token): within the chunk, each token's start (left in token_launch) and\n"
     "// each local route's earlier routes to its expert (left in token_rows); the chunk's routes per expert; all rows unused.\n"),
    (ROUTES, "change",
     "// Runs third (one block per chunk, one thread per token): every token's launch and the launches' first tokens;\n"
     "// token_rows goes to the count of earlier routes in the whole call; the chunk's routes per expert are added to\n"
     "// the launches' rows, once per chunk and launch (a chunk has fewer routes than a launch holds: two launches at\n"
     "// most).\n",
     "// Runs third (block per chunk, thread per token): every token's launch and the launches' first tokens; token_rows\n"
     "// counts earlier routes in the whole call; the chunk's routes per expert go to its launches' counts, once per launch\n"
     "// (two at most, asserted below).\n"),
    # ------------------------------------------------------------------ nvfp4_experts.cuh, comments of the change
    (EXPERTS, "change",
     "// One slot per row is the route-row build: every input row is one local route of a token. Launch l takes rows\n"
     "// [l MAXM, (l + 1) MAXM), which hold exactly the routes of tokens [launch_tokens[l], launch_tokens[l + 1]), grouped\n"
     "// by local expert and in token order within an expert (the layout kernels of nvfp4_experts_routes.cuh).\n",
     "// One slot per row is the route-row build: each input row is one local route. Launch l's rows [l MAXM, (l + 1) MAXM)\n"
     "// hold exactly the routes of tokens [launch_tokens[l], launch_tokens[l + 1]), grouped by local expert, in token\n"
     "// order within an expert (laid out by nvfp4_experts_routes.cuh).\n"),
    (EXPERTS, "change",
     "// A token of the combine: the result is which of its TOPK routes are local. Route rows: row_entry is this lane's\n"
     "// entry of the token's row list (lane r: the row of its route r, -1 past its local routes), kept in row, and the\n"
     "// routing weight of this lane's route is requested along with z. Token builds: row is the token's first row.\n"
     "// Requests this thread's slice of each route's z into stage ([route][32 lanes][2]); the caller commits the\n"
     "// cp.async group.\n",
     "// A token of the combine: returns which of its TOPK routes are local, and requests this thread's slice of each\n"
     "// one's z into stage ([route][32 lanes][2]; the caller commits the cp.async group). Route rows: row_entry, kept in\n"
     "// row, is lane r's entry of the token's row list (route r's row, -1 past the local routes), and the lane's routing\n"
     "// weight is requested with z. Token builds: row is the token's first row.\n"),
    (EXPERTS, "change",
     "// out[t] = sum over t's local slots of topw * z / rms(z). Token t goes to CTA t % grid; consumer warp w takes\n"
     "// features [512 w, 512 w + 512), 16 per lane. Compact on purpose: this code runs once per launch at its very end,\n"
     "// when its instructions may have left L2: rolled slot loops, z staged in the (now idle) weight ring. The 8-slot\n"
     "// builds preload the first 8 tokens' routing weights at kernel start. A route-row launch gives a CTA tens of\n"
     "// tokens, each a chain of memory round trips: there the next token's z and routing weights are requested (into a\n"
     "// second staging buffer) before this token's are waited for, and the row list of the token after that one round\n"
     "// trip earlier still.\n",
     "// out[t] = sum over t's local slots of topw * z / rms(z); token t on CTA t % grid, consumer warp w on features\n"
     "// [512 w, 512 w + 512), 16 per lane. Compact (it runs once per launch, at the end, its code may have left L2): rolled\n"
     "// slot loops, z staged in the idle weight ring; 8-slot builds preload the first 8 tokens' routing weights at kernel\n"
     "// start. Route rows (tens of tokens per CTA, each a chain of round trips): the next token's z and routing weights\n"
     "// go into a second staging buffer before this token's are waited for, and the row list of the token after that one\n"
     "// round trip earlier still.\n"),
    # ------------------------------------------------------------------ nvfp4_experts.cuh, older comments
    (EXPERTS, "older",
     "// This CTA's work in phase ph: W units i = r G + (r even ? b : G - 1 - b) (snake over CTAs, counted in\n"
     "// build_order), then a contiguous range of A units sized so that every CTA's cost is about the same. The W cost of\n"
     "// every CTA comes from a difference array: in each snake row, each W expert's units cover one range of CTAs.\n"
     "// Run by the reducer warp at kernel start (off the critical path); published through S.rready[ph].\n",
     "// This CTA's work in phase ph: W units i = r G + (r even ? b : G - 1 - b) (snake over CTAs, counted in build_order),\n"
     "// then a contiguous range of A units that evens out the CTAs' costs. Each CTA's W cost comes from a difference\n"
     "// array (per snake row, a W expert's units cover one range of CTAs). Run by the reducer warp at kernel start (off\n"
     "// the critical path); published through S.rready[ph].\n"),
    (EXPERTS, "older",
     "// consumer warps: per-expert pair lists in token order (deterministic, identical in every CTA)\n"
     "// Consumer warps 1-7 build them while warp 0 builds the schedule, which keeps ~1.3 us of cold code off the\n"
     "// consumers' start-up path; offsets come straight from the counts.\n",
     "// consumer warps: per-expert pair lists in token order (deterministic, identical in every CTA)\n"
     "// Warps 1-7 build them while warp 0 builds the schedule (~1.3 us of cold code off the consumers' start-up path);\n"
     "// offsets come straight from the counts.\n"),
    (EXPERTS, "older",
     "  // Sentinel restore, off the critical path: this call's routing is recorded for the next call (its copy), and the\n"
     "  // rows the previous call wrote in the other copy (which the next call uses) go back to 0xFFFF here, mid-call,\n"
     "  // by every CTA's helper warp (pairs b, b + G, ...), instead of in the combine at the very end.\n",
     "  // Sentinel restore, mid-call and off the critical path (not in the combine): this call's routing is recorded for\n"
     "  // the next call (its copy); the rows the previous call wrote in the other copy (the next call's) go back to\n"
     "  // 0xFFFF, by every CTA's helper warp (pairs b, b + G, ...).\n"),
    (EXPERTS, "older",
     "// W epilogues as rolled loops: two accumulator quads per iteration, then the (register) array shifts down by 8 with\n"
     "// static indices. Unrolled, each token variant's epilogue is ~9 KB of code that a CTA's first unit of the variant\n"
     "// fetches cold behind the in-flight weights.\n",
     "// W epilogues as rolled loops (two accumulator quads per iteration, then the register array shifts down by 8 with\n"
     "// static indices): unrolled, each token variant's ~9 KB epilogue is fetched cold by a CTA's first unit of it,\n"
     "// behind the in-flight weights.\n"),
    (EXPERTS, "older",
     "    // Builds for small batches compile only the token variants they can meet; every other\n"
     "    // variant's code stays out of the binary (cold instruction fetch after the L2 flush: a smaller kernel starts\n"
     "    // faster)\n",
     "    // Builds for small batches compile only the token variants they can meet; every other variant's code stays out\n"
     "    // of the binary (cold instruction fetch after the L2 flush: a smaller kernel starts faster)\n"),
    (EXPERTS, "older",
     "  // n = -2, -1: dry passes through this same loop body (an A unit of each kind with no columns: scratch-row stores,\n"
     "  // no count, no barriers) while the warp waits for the first unit anyway. Its code is cold, and fetched later\n"
     "  // under the weight stream the first epilogue took ~4.6 us, which left this warp units behind the consumers and\n"
     "  // delayed every expert's W13 completion (the W2 handoff).\n",
     "  // n = -2, -1: dry passes through this loop body (an A unit of each kind with no columns: scratch-row stores, no\n"
     "  // count, no barriers) while the warp waits anyway: fetched cold under the weight stream, the first epilogue took\n"
     "  // ~4.6 us, leaving this warp units behind and delaying every expert's W13 completion (the W2 handoff).\n"),
]


def main() -> None:
    files, log = {}, []
    for n, (rel, tier, old, new) in enumerate(EDITS, 1):
        t = files.get(rel) or (SRC / rel).read_text()
        assert t.count(old) == 1, (n, rel, t.count(old), old[:80])
        assert all(len(l) <= 120 for l in new.splitlines()), (n, [len(l) for l in new.splitlines()])
        files[rel] = t.replace(old, new)
        saved = len(old) - len(new) + (old.count("\n") - new.count("\n"))  # patch bytes: one '+' per added line
        log.append(f"[{n}] {rel.rsplit('/', 1)[1]} ({tier}, {saved} patch B)\n  OLD:\n{old}  NEW:\n{new}")
    for rel, t in files.items():
        p = OUT / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(t)
    (HERE / "trim_wording.txt").write_text("\n".join(log))
    print(f"{len(EDITS)} edits in {len(files)} files")


if __name__ == "__main__":
    main()
