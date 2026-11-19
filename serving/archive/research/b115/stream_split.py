#!/usr/bin/env python3
"""b115 job P: does the lookup's change of step boundaries change what a STREAMING chat client sees
(reasoning_content / content split by the Muse reasoning parser)? CPU only, the tree's own code, no GPU.

Run inside okc-real (needs /nvme for the records and the step logs):
    docker exec -i okc-real bash -lc 'cd /tmp && PYTHONPATH=/work/serving/research/b119/tree-cand21/python \
        python /work/serving/research/b115/stream_split.py --tag cand4 [--prompt-stretches]'

Per turn: the reply's token ids (record) and the per-step commit lengths of the LIVE replay runs with the lookup
OFF and ON (research/b115/live_ab.sh dumps live-<tag>-L0 / -L1: chunks = [1 token from prefill] + one chunk per
verify step of `emitted` tokens), plus a one-token-per-chunk control.
 (1) incremental detokenisation: the tree's own DetokenizerManager._decode_batch_token_id_output, called per chunk on
     a bare instance (tokenizer from the tree's get_tokenizer("/nvme/muse"), surrogate context = the last 5 prompt
     ids exactly as Req.init_incremental_detokenize, skip_special_tokens=False as serving_chat sets for "muse",
     spaces_between_special_tokens=True, finished_reason {"type": "length"} on the last chunk);
 (2) every text delta goes to ReasoningParser("muse", stream_reasoning, force_reasoning, request, tokenizer,
     tool_call_parser_active).parse_stream_chunk, and parse_stream_end() on the last chunk, as
     serving_chat._process_reasoning_stream does; reasoning / normal texts are concatenated;
 (3) non-streaming: parse_non_stream(full text) with stream_reasoning=False, as serving_chat ~2936.
Configs: force_reasoning in (True, False) x force_nonempty_content in (False, True) x tool_call_parser_active in
(False, True) (with tools present the Muse detector keeps channel framing for the tool-call parser; this script
compares the detector's split, i.e. what reaches the tool-call parser, not the tool-call parser's own output).
"""
import argparse
import glob
import json
import os
import types

from safetensors import safe_open

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.managers.detokenizer_manager import DetokenizerManager
from sglang.srt.parser import reasoning_parser as rpmod
from sglang.srt.parser.reasoning_parser import ReasoningParser
from sglang.srt.utils.hf_transformers_utils import get_tokenizer

ROOT = "/nvme/b115"
INIT_OFF = 5  # INIT_INCREMENTAL_DETOKENIZATION_OFFSET in schedule_batch.py


def make_detok(tok):
    dm = DetokenizerManager.__new__(DetokenizerManager)
    dm.tokenizer = tok
    dm.decode_status = {}
    dm.vocab_size = None
    dm.disable_tokenizer_batch_decode = False
    dm.is_tool_call_parser_gpt_oss = False
    dm.tool_close_token_ids = []
    return dm


def detok_deltas(dm, prompt_tail, out_ids, chunks, rid):
    """Text deltas the detokenizer emits for this chunking (bs = 1 per call)."""
    deltas = []
    pos = 0
    first = True
    for k, n in enumerate(chunks):
        new = out_ids[pos: pos + n]
        pos += n
        last = k == len(chunks) - 1
        if first:
            ids = list(prompt_tail) + list(new)
            read_offset = len(prompt_tail)
            first = False
        else:
            ids = list(new)
            read_offset = None
        recv = types.SimpleNamespace(
            rids=[rid], decoded_texts=[""], decode_ids=[ids], read_offsets=[read_offset],
            finished_reasons=[{"type": "length", "length": len(out_ids)} if last else None], no_stop_trim=[False],
            skip_special_tokens=[False], spaces_between_special_tokens=[True])
        deltas.append(dm._decode_batch_token_id_output(recv)[0])
    assert pos == len(out_ids), (pos, len(out_ids))
    return deltas


def make_request(fne, tools):
    body = {"model": "m", "messages": [{"role": "user", "content": "x"}]}
    if fne:
        body["chat_template_kwargs"] = {"force_nonempty_content": True}
    if tools:
        body["tools"] = [{"type": "function", "function": {"name": "get_weather", "description": "d",
                                                            "parameters": {"type": "object", "properties": {}}}}]
    return ChatCompletionRequest(**body)


def stream_parse(deltas, fr, fne, tcp, tok):
    p = ReasoningParser("muse", True, fr, make_request(fne, tcp), tokenizer=tok, tool_call_parser_active=tcp)
    R, N = [], []
    for k, d in enumerate(deltas):
        r, n = p.parse_stream_chunk(d)
        if k == len(deltas) - 1:
            er, en = p.parse_stream_end()
            if er:
                r = (r or "") + er
            if en:
                n = (n or "") + en
        R.append(r or "")
        N.append(n or "")
    return "".join(R), "".join(N)


def nonstream_parse(text, fr, fne, tcp, tok):
    p = ReasoningParser(model_type="muse", stream_reasoning=False, force_reasoning=fr, request=make_request(fne, tcp),
                        tokenizer=tok, tool_call_parser_active=tcp)
    r, n = p.parse_non_stream(text)
    return r or "", n or ""


def header_spans(text):
    M, S = rpmod.MESSAGE, rpmod.START
    spans, prev_end, k = [], 0, text.find(M)
    while k != -1:
        seg = text[prev_end:k]
        h = seg.rfind(S)
        if h == -1:
            h = seg.rfind(" to=")
        if h != -1:
            spans.append((prev_end + h, k + len(M)))
        prev_end = k + len(M)
        k = text.find(M, prev_end)
    return spans


def boundaries_in_headers(deltas, spans):
    pos, cnt = 0, 0
    for d in deltas[:-1]:
        pos += len(d)
        cnt += any(a < pos < b for a, b in spans)
    return cnt


def chunks_of(steplog):
    steps = [json.loads(l) for l in open(steplog)]
    return [1] + [s["emitted"] for s in steps if not s.get("overrun") and "emitted" in s]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="cand4")
    ap.add_argument("--prompt-stretches", action="store_true")
    ap.add_argument("--json", default="/work/serving/research/b115/stream_split.json")
    args = ap.parse_args()
    tok = get_tokenizer("/nvme/muse")
    dm = make_detok(tok)
    d0 = os.path.join(ROOT, f"live-{args.tag}-L0", "model__none__r0")
    d1 = os.path.join(ROOT, f"live-{args.tag}-L1", "model__none__r0")
    items = []
    for f in sorted(glob.glob(os.path.join(d1, "fresh1__*.jsonl"))):
        name = os.path.basename(f)[:-6]
        conv, turn = name.split("__", 1)[1].rsplit("_", 1)
        with safe_open(f"/nvme/records/fresh1/{conv}/{turn}/record.safetensors", framework="np") as g:
            prompt = g.get_tensor("prompt_ids").tolist()
            out = g.get_tensor("output_ids").tolist()
        items.append((name, "fresh", prompt[-INIT_OFF:], out, chunks_of(os.path.join(d0, name + ".jsonl")), chunks_of(f)))
    if args.prompt_stretches:
        for f in sorted(glob.glob(os.path.join(d1, "*@*.jsonl"))):
            name = os.path.basename(f)[:-6]
            rec = name.split("_000@")[0].replace("__", "/")
            S, L = map(int, name.split("@")[1].split("+"))
            with safe_open(f"/nvme/records/{rec}/000/record.safetensors", framework="np") as g:
                ids = g.get_tensor("prompt_ids").tolist()
            items.append((name, "prompt", ids[S - INIT_OFF:S], ids[S:S + L], chunks_of(os.path.join(d0, name + ".jsonl")), chunks_of(f)))
    configs = [(fr, fne, tcp) for fr in (True, False) for fne in (False, True) for tcp in (False, True)]
    res = {"configs": {}, "turns": {}}
    lines = []
    for name, kind, tail, out, c0, c1 in items:
        assert sum(c0) == len(out) and sum(c1) == len(out), (name, sum(c0), sum(c1), len(out))
        dl = {"off": detok_deltas(dm, tail, out, c0, name + "/off"), "on": detok_deltas(dm, tail, out, c1, name + "/on"),
              "tok": detok_deltas(dm, tail, out, [1] * len(out), name + "/tok")}
        full = {k: "".join(v) for k, v in dl.items()}
        whole = tok.decode(out, skip_special_tokens=False)
        spans = header_spans(full["off"])
        tr = dict(kind=kind, chunks_off=len(c0), chunks_on=len(c1), same_boundaries=c0 == c1,
                  text_equal=len(set(full.values())) == 1, text_equals_whole_decode=full["off"] == whole,
                  headers=len(spans), boundaries_in_header_off=boundaries_in_headers(dl["off"], spans),
                  boundaries_in_header_on=boundaries_in_headers(dl["on"], spans),
                  boundaries_in_header_tok=boundaries_in_headers(dl["tok"], spans), configs={})
        for cfg in configs:
            fr, fne, tcp = cfg
            outs = {k: stream_parse(dl[k], fr, fne, tcp, tok) for k in ("off", "on", "tok")}
            outs["nonstream"] = nonstream_parse(full["off"], fr, fne, tcp, tok)
            key = f"force_reasoning={fr},force_nonempty_content={fne},tool_call_parser_active={tcp}"
            same_all = len({v for v in outs.values()}) == 1
            same_offon = outs["off"] == outs["on"]
            c = res["configs"].setdefault(key, dict(turns=0, offon_differ=0, any_differ=0, examples=[]))
            c["turns"] += 1
            c["offon_differ"] += not same_offon
            c["any_differ"] += not same_all
            entry = dict(same_all=same_all, same_offon=same_offon,
                         differs=[k for k in ("on", "tok", "nonstream") if outs[k] != outs["off"]])
            if not same_all and len(c["examples"]) < 6:
                for k in entry["differs"]:
                    for part, idx in (("reasoning", 0), ("content", 1)):
                        a, b = outs["off"][idx], outs[k][idx]
                        i = first_diff(a, b)
                        if i is not None:
                            c["examples"].append(dict(turn=name, vs=k, part=part, pos=i, off=a[max(0, i - 40): i + 40],
                                                      other=b[max(0, i - 40): i + 40]))
                            break
            tr["configs"][key] = entry
        res["turns"][name] = tr
    # report
    fresh = [n for n, t in res["turns"].items() if t["kind"] == "fresh"]
    pr = lines.append
    allsame = all(c["any_differ"] == 0 for c in res["configs"].values())
    pr(("IDENTICAL: " if allsame else "DIFFERENT: ") +
       f"(reasoning_content, content) of OFF chunking / ON chunking / one token per chunk / non-streaming parse agree on "
       f"{'all' if allsame else 'not all'} turns in all {len(configs)} parser configs ({len(fresh)} fresh1 turns"
       f"{', ' + str(len(res['turns']) - len(fresh)) + ' prompt stretches' if len(res['turns']) > len(fresh) else ''})")
    pr(f"detokenised text equal across the three chunkings on {sum(t['text_equal'] for t in res['turns'].values())}/"
       f"{len(res['turns'])} turns; equal to tokenizer.decode(all ids) on {sum(t['text_equals_whole_decode'] for t in res['turns'].values())}")
    pr(f"step boundaries OFF != ON on {sum(not t['same_boundaries'] for t in res['turns'].values())} turns "
       f"({', '.join(n for n, t in res['turns'].items() if not t['same_boundaries'] and t['kind'] == 'fresh')} among fresh1)")
    for key, c in res["configs"].items():
        pr(f"  {key}: OFF v ON differ on {c['offon_differ']}/{c['turns']} turns; any of the four differ on {c['any_differ']}")
        for e in c["examples"]:
            pr(f"      {e['turn']} OFF v {e['vs']} {e['part']} first diff at char {e['pos']}: OFF {e['off']!r} | {e['vs']} {e['other']!r}")
    pr("channel headers and chunk boundaries inside a header (between <|start|> / ' to=' and <|message|>), per fresh1 turn:")
    for n in fresh:
        t = res["turns"][n]
        pr(f"  {n}: headers {t['headers']}, boundaries in header OFF {t['boundaries_in_header_off']} / ON "
           f"{t['boundaries_in_header_on']} / per-token {t['boundaries_in_header_tok']}; chunks OFF {t['chunks_off']} ON {t['chunks_on']}")
    if len(res["turns"]) > len(fresh):
        ps = [t for t in res["turns"].values() if t["kind"] == "prompt"]
        pr(f"prompt stretches: headers {sum(t['headers'] for t in ps)}, boundaries in header OFF "
           f"{sum(t['boundaries_in_header_off'] for t in ps)} / ON {sum(t['boundaries_in_header_on'] for t in ps)}")
    txt = "\n".join(lines)
    print(txt)
    json.dump(res, open(args.json, "w"), indent=1)
    open(args.json[:-5] + ".txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
