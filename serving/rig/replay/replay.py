"""Replay target for SGLang's DFLASH worker (rig-only; loaded by rig/replay/sitecustomize.py).

The target model's forward is replaced by a lookup into a recorded turn (rig/real recorder):
  - prefill (EXTEND): packed tap hidden states [T, 5*8192] for the prompt positions (recorded tail,
    zeros for positions older than the tail) and, for the last prompt position, logits whose argmax
    is output_ids[0];
  - verify (TARGET_VERIFY): for every block row at absolute position p, logits whose argmax is the
    recorded token at p+1, and the recorded tap hidden states at p if the row's input tokens 0..j
    all lie on the recorded path (zeros otherwise; the worker only commits on-path rows).
Everything after the target forward (greedy accept, draft KV materialization, the drafter itself,
its CUDA graph, its selector head) is stock SGLang.

A request selects its record and settings through its rid:
    rp::<run>::<conv>::<turn>::<policy>::<corrupt>::<rep>
policy  : model | lookup:<min_n> | oracle | streak:<min_n> | streakc:<min_n>
corrupt : none | zero | shuffle | window:<W>    (what the drafter is fed; the outputs stay exact)

The draft-override hook (_rig_draft_hook, called by a one-line source shim right before the verify
input is built) logs every step and, if the policy says so, replaces the request's 7 drafts with a
prompt-lookup proposal computed from the request's own tokens (prompt + tokens generated so far).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time

import torch

RECORDS = os.environ.get("RIG_REPLAY_RECORDS", "/nvme/records/night1")
OUT = os.environ.get("RIG_REPLAY_OUT", "/nvme/replay")
TARGET = os.environ.get("RIG_REPLAY_TARGET", "/nvme/muse")
NUM_TAPS = 5
HIDDEN = 8192
BLOCK = 8
NDRAFT = BLOCK - 1
PAD_TOKEN = 200018  # target for logits rows past the recorded reply (never a real reply token there)
MASK_TOKEN = 200002  # the drafter's mask token
FILL_TOKEN = MASK_TOKEN  # filler for draft positions a policy leaves empty (never a reply token, and != the
# PAD_TOKEN the fake target answers past the recorded reply, so it is rejected there too)

sys.path.insert(0, "/work/serving/rig/traces")
from pld_sim import Index  # noqa: E402  (reference prompt-lookup index)

LOOKUP_NS = [16, 12, 8, 5, 3]


def log(msg):
    sys.stderr.write(f"[rig-replay pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


def parse_rid(rid):
    if not isinstance(rid, str) or not rid.startswith("rp::"):
        return None
    p = rid.split("::")
    if len(p) != 7:
        return None
    _, run, conv, turn, policy, corrupt, rep = p
    return dict(run=run, conv=conv, turn=turn, policy=policy, corrupt=corrupt, rep=rep)


def lead(prop, true):
    a = 0
    for x, y in zip(prop, true):
        if x != y:
            break
        a += 1
    return a


def lookup_continuation(idx, min_n, k):
    """Longest suffix match (n in LOOKUP_NS, >= min_n) of the token stream in idx; returns (n, k tokens
    that followed its most recent earlier occurrence j). pld_sim.Index proposes seq[j+1 : j+8]; when
    fewer than k tokens follow j the copy continues periodically (it re-reads its own proposal), so
    the first len(seq)-j-1 tokens are exactly pld_sim's and the block is always full."""
    n, _ = idx.propose(min_n)
    if not n:
        return 0, None
    j = idx.prev[n]
    L = len(idx.seq)
    prop = []
    while len(prop) < k:
        src = j + 1 + len(prop)
        prop.append(idx.seq[src] if src < L else prop[src - L])
    return n, prop


def lookup_fallback(idx, min_n, k, window=None):
    """extfb lookup: longest suffix match n (LOOKUP_NS, 16 down to min_n) whose most recent earlier
    occurrence lies inside the last `window` tokens of the stream (None = whole stream); returns
    (n, up to k tokens that followed it). No periodic extension: tokens beyond the end of the
    known stream are not proposed (the caller keeps the drafter's own drafts there)."""
    L = len(idx.seq)
    for n in idx.ns:
        if n < min_n:
            break
        j = idx.prev[n]
        if j >= 0 and (window is None or j - n + 1 >= L - window):
            return n, list(idx.seq[j + 1 : j + 1 + k])
    return 0, []


def lookup_proposal(idx, k=NDRAFT):
    return lookup_continuation(idx, min(LOOKUP_NS), k)


def with_appended(idx, toks, fn):
    """Run fn() with toks temporarily appended to the pld_sim Index, then undo the append."""
    n0 = len(idx.seq)
    prev0 = dict(idx.prev)
    undo = []
    for t in toks:
        i = len(idx.seq)
        for n in idx.ns:
            if i + 1 >= n:
                key = tuple(idx.seq[i + 1 - n : i]) + (t,)
                undo.append((n, key, idx.last[n].get(key)))
        idx.append(t)
    try:
        return fn()
    finally:
        for n, key, old in reversed(undo):
            if old is None:
                idx.last[n].pop(key, None)
            else:
                idx.last[n][key] = old
        del idx.seq[n0:]
        idx.prev = prev0


def load_dense(info):
    """Drafter proposals at block 8 for every reply position, from a `dense` run (pos -> 7 tokens)."""
    d = os.environ.get("RIG_REPLAY_DENSE")
    if not d:
        raise RuntimeError("ext policies need RIG_REPLAY_DENSE=<run>/dense__none__r0")
    out = {}
    for l in open(os.path.join(d, f"{info['conv']}_{info['turn']}.jsonl")):
        e = json.loads(l)
        if "draft" in e:
            out[e["pos"]] = e["draft"][:NDRAFT]
    return out


class Turn:
    """One replayed request: the record, the lookup index, the per-step log."""

    def __init__(self, rid, info):
        from safetensors.torch import load_file

        self.rid, self.info = rid, info
        self.t0 = time.time()
        d = os.path.join(RECORDS, info["conv"], info["turn"])
        t = load_file(os.path.join(d, "record.safetensors"))
        self.prompt = t["prompt_ids"].tolist()
        self.output = t["output_ids"].tolist()
        self.P0 = len(self.prompt)
        self.n_out = len(self.output)
        self.seq = self.prompt + self.output
        self.L = len(self.seq)
        tail_pos = t["prompt_tail_positions"]
        n_tail = int(tail_pos.numel())
        self.base = self.P0 - n_tail
        hid = torch.cat([t["prompt_tail_hidden"], t["gen_hidden"]]).reshape(-1, NUM_TAPS * HIDDEN)
        pos = torch.cat([tail_pos, t["gen_positions"]]).long()
        assert torch.equal(pos, torch.arange(self.base, self.base + hid.shape[0])), "record positions not contiguous"
        self.n_rows = hid.shape[0]
        corrupt = info["corrupt"]
        if corrupt == "zero":
            hid.zero_()
        elif corrupt == "shuffle":
            g = torch.Generator().manual_seed(1234)
            hid = hid[torch.randperm(self.n_rows, generator=g)]
        elif corrupt.startswith("window:"):
            w = int(corrupt.split(":")[1])
            keep_from = max(0, self.P0 - w - self.base)
            hid[:keep_from].zero_()
        elif corrupt.startswith("shift:"):
            # position p gets the recorded state of position p - k (alignment check)
            k = int(corrupt.split(":")[1])
            hid = torch.roll(hid, shifts=k, dims=0)
            if k > 0:
                hid[:k].zero_()
            elif k < 0:
                hid[k:].zero_()
        elif corrupt != "none":
            raise ValueError(f"unknown corrupt mode {corrupt}")
        dev = torch.device("cuda", torch.cuda.current_device())
        self.hid = hid.to(dev)
        self.seq_gpu = torch.tensor(self.seq + [PAD_TOKEN], dtype=torch.int64, device=dev)
        self.load_s = time.time() - self.t0
        self.policy = info["policy"]
        self.idx = Index(LOOKUP_NS)
        self.steps = []
        self.pending = None
        self.errors = []
        self.closed = False
        self.prev_lookup_full = False  # streak: previous step's lookup proposal fully correct (oracle knowledge)
        self.prev_lookup_consistent = False  # streakc: ... consistent with every token the step committed
        self.prefill_rows = 0
        self.verify_calls = 0
        self.dense = load_dense(info) if self.policy.startswith("ext") and not self.policy.startswith("extfb") else None

    # ---- fake target -------------------------------------------------------------------------
    def rows(self, pos, on):
        """Recorded packed tap hidden states at absolute positions pos [n] (zeros where ~on)."""
        rel = pos - self.base
        ok = on & (rel >= 0) & (rel < self.n_rows)
        out = self.hid[rel.clamp(0, self.n_rows - 1)]
        return out * ok.unsqueeze(1).to(out.dtype)

    def next_tokens(self, pos):
        return self.seq_gpu[(pos + 1).clamp(max=self.L)]

    def fill_extend(self, aux, pos, ids):
        if self.closed:
            return torch.full((1,), PAD_TOKEN, dtype=torch.int64, device=pos.device)
        good = bool((self.seq_gpu[pos.clamp(max=self.L)] == ids).all()) and int(pos.max()) < self.P0
        if not good:
            self.errors.append(f"extend input ids/positions disagree with the record (pos {int(pos.min())}..{int(pos.max())})")
            log(f"{self.rid}: {self.errors[-1]}")
        aux.copy_(self.rows(pos, torch.ones_like(pos, dtype=torch.bool)))
        self.prefill_rows += int(pos.numel())
        return self.next_tokens(pos[-1:])

    def fill_verify(self, aux, pos, ids):
        self.verify_calls += 1
        if self.closed:
            aux.zero_()
            return torch.full_like(pos, PAD_TOKEN)
        match = self.seq_gpu[pos.clamp(max=self.L)] == ids
        on = torch.cumprod(match.to(torch.int32), 0).bool()
        aux.copy_(self.rows(pos, on))
        return self.next_tokens(pos)

    # ---- draft hook ----------------------------------------------------------------------------
    def on_draft(self, P, block):
        """block = [bonus, N-1 drafter tokens]. Returns N-1 replacement tokens or None."""
        if self.closed:
            return None
        g = P - self.P0 + 1  # reply tokens known before this step (the bonus at P is reply[g-1])
        drafts = [int(x) for x in block[1:]]
        nd = len(drafts)
        bonus = int(block[0])
        entry = dict(step=len(self.steps), pos=P, g=g, bonus=bonus, nd=nd, draft_graph=REG.last_draft_graph)
        if g >= self.n_out:
            entry["overrun"] = True
            self.steps.append(entry)
            self.pending = entry
            return None
        if self.seq[P] != bonus:
            self.errors.append(f"bonus token {bonus} at position {P} != recorded {self.seq[P]}")
            log(f"{self.rid}: {self.errors[-1]}")
        true = self.seq[P + 1 : min(P + 1 + nd, self.L)]
        # Lookup index over the request's own tokens: prompt + reply[:g].
        while len(self.idx.seq) < P + 1:
            self.idx.append(self.seq[len(self.idx.seq)])
        pol = self.policy
        a_model = lead(drafts, true)
        entry.update(remaining=self.n_out - g, draft=drafts, true=true, acc_model=a_model)
        chosen = None
        if pol == "dense":
            # Data collection: log the drafter, then force a rejection so the next step is at P+1.
            fill = FILL_TOKEN if true[0] != FILL_TOKEN else PAD_TOKEN
            chosen = [fill] * nd
            entry.update(used="dense")
        elif pol.startswith("extfb:"):
            # positions 1..7: this step's N-block drafter; 8..N-1: lookup over prompt + reply so far
            # (incl. the bonus) + the 7 drafts, falling back to the drafter where it has no token.
            parts = pol.split(":")
            mn = int(parts[1])
            window = int(parts[2]) if len(parts) > 2 else None
            d7 = drafts[:NDRAFT]
            k = nd - NDRAFT
            n_ext, cont = with_appended(self.idx, d7, lambda: lookup_fallback(self.idx, mn, k, window))
            ext = [cont[i] if i < len(cont) else drafts[NDRAFT + i] for i in range(k)]
            chosen = d7 + ext
            entry.update(used=pol, ext=ext, ext_n=n_ext, ext_lookup_len=len(cont),
                         ext_attempted=bool(n_ext), acc_d8=lead(d7, true))
        elif pol.startswith("ext"):
            d8 = self.dense.get(P)
            if d8 is None:
                self.errors.append(f"no dense drafter-8 proposal at position {P}")
                log(f"{self.rid}: {self.errors[-1]}")
                d8 = drafts[:NDRAFT]
            k = nd - NDRAFT
            if pol == "extoracle":
                full = lead(d8, true) == NDRAFT
                ext = (true[NDRAFT:] + [FILL_TOKEN] * k)[:k] if full else [FILL_TOKEN] * k
                n_ext = None
                attempted = full
            else:
                mn = int(pol.split(":")[1])
                n_ext, ext = with_appended(self.idx, d8, lambda: lookup_continuation(self.idx, mn, k))
                attempted = bool(n_ext)
                if not n_ext:
                    ext = [FILL_TOKEN] * k
            chosen = list(d8) + list(ext)
            entry.update(used=pol, d8=list(d8), ext=ext, ext_n=n_ext, ext_attempted=attempted,
                         acc_d8=lead(d8, true))
        else:
            n, prop = lookup_proposal(self.idx, nd)
            a_look = lead(prop, true) if n else None
            use = "model"
            if pol == "model":
                pass
            elif pol.startswith("lookup:"):
                if n >= int(pol.split(":")[1]):
                    use = "lookup"
            elif pol == "oracle":
                if n and a_look > a_model:
                    use = "lookup"
            elif pol.startswith("streak:"):
                if n >= int(pol.split(":")[1]) and self.prev_lookup_full:
                    use = "lookup"
            elif pol.startswith("streakc:"):
                if n >= int(pol.split(":")[1]) and self.prev_lookup_consistent:
                    use = "lookup"
            else:
                raise ValueError(f"unknown policy {pol}")
            if pol.startswith("streak"):
                mn = int(pol.split(":")[1])
                self.prev_lookup_full = bool(n >= mn and a_look == len(true))
            entry.update(lookup=prop, lookup_n=n, acc_lookup=a_look, used=use)
            if use == "lookup":
                chosen = prop
        entry["predicted"] = lead(chosen, true) if chosen is not None else a_model
        self.steps.append(entry)
        self.pending = entry
        return chosen

    def on_commit(self, commit):
        e, self.pending = self.pending, None
        if e is None:
            return
        e["accepted"] = commit - 1
        if e.get("overrun"):
            return
        e["emitted"] = min(commit, e["remaining"])
        # The server's accept must equal the leading-match count of the proposal it verified
        # (beyond the recorded reply the fake target answers PAD_TOKEN, so it can only be smaller).
        exp = e["predicted"]
        if (len(e["true"]) == e["nd"] and commit - 1 != exp) or commit - 1 > exp:
            self.errors.append(f"step {e['step']}: server accepted {commit - 1}, expected {exp}")
            log(f"{self.rid}: {self.errors[-1]}")
        if self.policy.startswith("streakc"):
            mn = int(self.policy.split(":")[1])
            known = min(commit, e["nd"])  # tokens of P+1.. the step committed (accepted + bonus)
            self.prev_lookup_consistent = bool(e["lookup_n"] >= mn and e["acc_lookup"] >= known)
        if e["g"] + e["emitted"] >= self.n_out:
            self.finish()

    def finish(self):
        if self.closed:
            return
        self.closed = True
        info = self.info
        tag = f"{info['policy']}__{info['corrupt']}__r{info['rep']}".replace(":", "-")
        d = os.path.join(OUT, info["run"], tag)
        os.makedirs(d, exist_ok=True)
        steps = [s for s in self.steps if not s.get("overrun")]
        with open(os.path.join(d, f"{info['conv']}_{info['turn']}.jsonl"), "w") as f:
            for s in self.steps:
                f.write(json.dumps(s) + "\n")
        emitted = 1 + sum(s.get("emitted", 0) for s in steps)
        summ = dict(
            rid=self.rid, conv=info["conv"], turn=info["turn"], prompt_len=self.P0,
            verify_steps=len(steps), completion_tokens=emitted,
            accept_len=emitted / max(1, len(steps)),
            used_lookup=sum(s.get("used") == "lookup" for s in steps),
            overrun_steps=len(self.steps) - len(steps),
            prefill_rows=self.prefill_rows, verify_calls=self.verify_calls,
            load_s=round(self.load_s, 3), wall_s=round(time.time() - self.t0, 3),
            errors=self.errors,
        )
        with open(os.path.join(d, "turns.jsonl"), "a") as f:
            f.write(json.dumps(summ) + "\n")
        self.hid = None
        log(f"finished {self.rid}: steps {len(steps)} accept_len {summ['accept_len']:.3f} errors {len(self.errors)}")


class Registry:
    def __init__(self):
        self.by_rid = {}
        self.by_pool = {}
        self.pending = []
        self.last_draft_graph = None  # did the latest draft forward replay its CUDA graph
        self.lock = threading.Lock()

    def open(self, rid):
        st = self.by_rid.get(rid)
        if st is not None:
            return st
        info = parse_rid(rid)
        if info is None:
            return None
        # One turn at a time is all the rig needs; drop finished turns.
        for k in [k for k, v in self.by_rid.items() if v.closed]:
            del self.by_rid[k]
        st = Turn(rid, info)
        self.by_rid[rid] = st
        log(f"opened {rid}: prompt {st.P0}, tail rows from {st.base}, record load {st.load_s:.2f}s")
        return st


REG = Registry()


# ---- fake target forward ---------------------------------------------------------------------------
def fake_forward(self, input_ids, positions, forward_batch, input_embeds=None):
    fb = forward_batch
    mode = fb.forward_mode
    T = int(input_ids.shape[0]) if input_ids is not None else int(input_embeds.shape[0])
    dev = positions.device
    aux = torch.zeros((T, NUM_TAPS * HIDDEN), dtype=torch.bfloat16, device=dev)
    want = []
    if T > 0 and mode.is_target_verify():
        bs = int(fb.batch_size)
        w = T // bs
        pools = fb.req_pool_indices.tolist()
        for i in range(bs):
            sl = slice(i * w, (i + 1) * w)
            st = REG.by_pool.get(pools[i])
            if st is None:
                want.append(torch.full((w,), PAD_TOKEN, dtype=torch.int64, device=dev))
            else:
                want.append(st.fill_verify(aux[sl], positions[sl].long(), input_ids[sl].long()))
    elif T > 0 and mode.is_extend():
        lens = list(fb.extend_seq_lens_cpu) if fb.extend_seq_lens_cpu is not None else [T]
        pools = fb.req_pool_indices.tolist()
        rids = fb.rids or [None] * len(lens)
        s = 0
        for i, n in enumerate(lens):
            sl = slice(s, s + n)
            s += n
            st = REG.open(rids[i]) if rids[i] is not None else None
            if st is None:
                want.append(torch.full((1,), PAD_TOKEN, dtype=torch.int64, device=dev))
                continue
            REG.by_pool[pools[i]] = st
            want.append(st.fill_extend(aux[sl], positions[sl].long(), input_ids[sl].long()))
    hidden = torch.zeros((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    out = self.logits_processor(
        input_ids, hidden, self.lm_head, fb, aux if self.capture_aux_hidden_states else None
    )
    logits = out.next_token_logits
    if logits is not None and logits.shape[0] > 0:
        w = torch.cat(want) if want else torch.full((logits.shape[0],), PAD_TOKEN, dtype=torch.int64, device=dev)
        if w.shape[0] != logits.shape[0]:
            raise RuntimeError(f"replay: {w.shape[0]} target tokens for {logits.shape[0]} logits rows (mode {mode})")
        logits.zero_()
        logits.scatter_(1, w.view(-1, 1), 1.0)
    return out


# ---- draft hook (called inside DFlashWorkerV2.forward_batch_generation) ---------------------------
def draft_hook(worker, batch, draft_tokens, prefix_lens):
    if not REG.by_rid:
        return draft_tokens
    reqs = batch.reqs
    sts = [REG.by_rid.get(r.rid) for r in reqs]
    if not any(st is not None for st in sts):
        return draft_tokens
    P = prefix_lens.tolist()
    blocks = draft_tokens.tolist()
    # A worker with its own prompt-lookup extension (wt-lookup tree): its per-row match word,
    # (length << 32) | end position or -1, for the step log.
    mbuf = getattr(worker, "_lookup_matches_buf", None)
    kmatch = mbuf[: len(sts)].tolist() if mbuf is not None and getattr(worker, "_lookup_num_given", None) else None
    REG.pending = []
    for i, st in enumerate(sts):
        if st is None:
            continue
        new = st.on_draft(int(P[i]), blocks[i])
        if kmatch is not None and st.steps and st.steps[-1]["pos"] == int(P[i]):
            st.steps[-1]["kmatch"] = int(kmatch[i])
        REG.pending.append((i, st))
        if new is not None:
            draft_tokens[i, 1:].copy_(torch.tensor(new, dtype=draft_tokens.dtype), non_blocking=False)
    return draft_tokens


def after_step(result):
    if not REG.pending:
        return
    pend, REG.pending = REG.pending, []
    commit = result.accept_lens.tolist()
    for i, st in pend:
        st.on_commit(int(commit[i]))


# ---- target weights ------------------------------------------------------------------------------------
def load_real_target_tensors(model):
    """Overwrite the dummy-initialised target embedding and lm_head with the checkpoint's."""
    from safetensors import safe_open

    idx = json.load(open(os.path.join(TARGET, "model.safetensors.index.json")))["weight_map"]
    t0 = time.time()
    lm = model.model.language_model
    pairs = [
        ("model.language_model.embed_tokens.weight", lm.embed_tokens.weight),
        ("lm_head.weight", model.lm_head.weight),
        ("model.language_model.norm.weight", getattr(lm.norm, "weight", None)),
    ]
    for name, param in pairs:
        if param is None:
            continue
        with safe_open(os.path.join(TARGET, idx[name]), framework="pt", device="cpu") as f:
            w = f.get_tensor(name)
        assert param.shape[1:] == w.shape[1:] and param.shape[0] >= w.shape[0], (name, param.shape, w.shape)
        with torch.no_grad():
            param.data[: w.shape[0]].copy_(w.to(param.dtype))
            if param.shape[0] > w.shape[0]:
                param.data[w.shape[0] :].zero_()
    if hasattr(lm.norm, "precompute_effective_weight"):
        lm.norm.precompute_effective_weight()
    log(f"real embed_tokens / lm_head / norm loaded from {TARGET} in {time.time() - t0:.1f}s")
