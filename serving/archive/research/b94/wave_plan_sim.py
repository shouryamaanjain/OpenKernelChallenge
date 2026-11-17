"""How much of a first wave the unread-work plan (wt-pl9r / wt-pl9s) leaves out, by rows (CPU arithmetic).

    python3 research/b94/wave_plan_sim.py
First wave: USERS prompts of 74,160 tokens packed in arrival order into passes of 32,768 rows (chunked prefill), each
pass cut like layernorm_sp.pipeline_cuts (PL9q3: part size, minimum part 4,096, one-part passes halved). A part
captures taps iff it holds a row within WINDOW of its request's prompt end; it runs the last layer iff it holds a
prompt's final row.
"""
PROMPT, CHUNK, MIN_PART, WINDOW = 74160, 32768, 4096, 2057


def cuts(n, part):
    c = [x for x in range(part, n, part) if n - x >= MIN_PART]
    if not c and n >= MIN_PART:
        c = [-(-(n // 2) // 8) * 8]
    return c


def wave(users, part):
    rows_total = rows_no_taps = rows_no_tail = draft_rows = 0
    passes = parts = 0
    reqs = [PROMPT] * users  # remaining rows
    done = [0] * users
    i = 0
    while i < users:
        # one pass: fill up to CHUNK rows from the requests in order
        room, segs = CHUNK, []  # (request, start position, rows)
        j = i
        while j < users and room > 0:
            take = min(room, reqs[j])
            segs.append((j, done[j], take))
            done[j] += take; reqs[j] -= take; room -= take
            if reqs[j] == 0:
                j += 1
            else:
                break
        i = j
        n = CHUNK - room
        passes += 1
        bounds = [0] + cuts(n, part) + [n]
        # row ranges of the pass with draft context / last-layer output
        draft, tail, row = [], [], 0
        for _, pos, take in segs:
            first = max(PROMPT - WINDOW - pos, 0)
            if first < take:
                draft.append((row + first, row + take))
                draft_rows += take - first
            if pos + take == PROMPT:
                tail.append((row + take - 1, row + take))
            row += take
        for a, b in zip(bounds, bounds[1:]):
            parts += 1
            rows_total += b - a
            if not any(x < b and a < y for x, y in draft):
                rows_no_taps += b - a
            if not any(x < b and a < y for x, y in tail):
                rows_no_tail += b - a
    return passes, parts, rows_total, rows_no_taps / rows_total, rows_no_tail / rows_total, draft_rows / rows_total


print("users part  passes parts | rows in parts without taps | without last-layer output | rows that get draft context")
for users in (1, 4, 16, 32):
    for part in (16384, 10928):
        p, k, rows, no_taps, no_tail, d = wave(users, part)
        print(f"{users:5d} {part:5d} {p:6d} {k:5d} | {no_taps:6.3f} | {no_tail:6.3f} | {d:6.4f}")
