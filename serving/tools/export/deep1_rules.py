"""Redaction rules for research/deep/1-public-solutions.md: other teams' judged scores and placings are replaced; their
public repositories, their per-shape kernel timings and the gains they report for single techniques stay. The patterns are
generic on purpose: this file must not carry the numbers it removes."""
import re

N = rb"[0-9][0-9.,]*"


def _spread(m):
    out = []
    for g in (m.group(2), m.group(4)):
        v = [float(x) for x in g.split(b"/")]
        out.append(b"[%d scores removed; spread about %.1f%%]" % (len(v), (max(v) - min(v)) / min(v) * 100))
    return m.group(1) + b" **" + out[0] + b"**; " + m.group(3) + b" **" + out[1] + b"**."


def _unpack(m):
    a, b = float(m.group(1)), float(m.group(2))
    return b"Eight-op FP4 unpack: **[aggregate times and score removed; about %.1f%% faster]**." % ((a - b) / a * 100)


def _shape_tables(m):
    """Sections 4.1 to 4.3: `SGLang / submission` pairs keep the SGLang side; the two-team diagnostic of 4.2 keeps only its ratio."""
    def diag(r):        # groups: 1 = "| M | sglang", 2 = production, 3 = empty ring
        prod, ring = float(r.group(2)), float(r.group(3))
        return r.group(1) + b" / [removed] | [times removed; empty-ring / production = %.2f] |" % (ring / prod)
    region = m.group(0)
    s, e = region.index(b"### 4.2 "), region.index(b"### 4.3 ")
    mid = re.sub(rb"^(\| [0-9]+ \| " + N + rb") / " + N + rb" \| (" + N + rb") / (?:approximately )?(" + N + rb") \|$", diag, region[s:e], flags=re.M)
    region = region[:s] + mid + region[e:]
    return re.sub(rb"(?<![0-9.])(" + N + rb") / " + N + rb"(?![0-9])", rb"\1 / [removed]", region)


DEEP1 = [
    (re.compile(rb"### 4\.1 Per-Shape.*?(?=### 4\.4 )", re.S), _shape_tables),
    # executive summary and the official table: the board's best results
    (re.compile(rb"report best speedups of \*\*[^*\n]+\*\* over"), b"report best speedups of **[board scores removed]** over"),
    (re.compile(rb"^(\| `muse_[a-z0-9_]+` \| " + N + rb" ms \| )" + N + rb" ms \| " + N + rb"x \|", re.M), rb"\1[removed] | [removed] |"),
    # the table of public implementations: per-team score tuples
    (re.compile(rb"^(\| [^|\n]+ \| )(?:Approximately )?\*\*[0-9][0-9. /\-]*\*\* \|", re.M), rb"\1[scores removed] |"),
    (re.compile(rb"Decode \*\*" + N + rb"\*\* best, \*\*" + N + rb"\*\* last\."), b"[scores removed]"),
    (re.compile(rb"unchanged base scored " + N + rb"x,"), b"unchanged base scored [removed],"),
    # section 4.4: judge aggregates and scores of single teams
    (re.compile(rb"^(\| [^|\n]*H200 judge \| )Decode \*\*[^|\n]+\|", re.M), rb"\1[judge aggregate results removed] |"),
    (re.compile(rb"^(\| [^|\n]*exact checked-in files \| )[^|\n]+\|", re.M), rb"\1[scores removed] |"),
    (re.compile(rb"; aggregate \*\*" + N + rb" -> " + N + rb" ms\*\*"), b"; aggregate **[removed]**"),
    (re.compile(rb"Eight-op FP4 unpack: \*\*(" + N + rb") -> (" + N + rb") ms\*\*, approximately \*\*" + N + rb"x\*\* versus baseline\."), _unpack),
    (re.compile(rb"Decode score \*\*" + N + rb" -> " + N + rb"x\*\*, MoE \*\*" + N + rb" -> " + N + rb"x\*\*\."), b"Decode score **[removed]**, MoE **[removed]**."),
    (re.compile(rb"^(\| [^|\n]+, H200 projections \| )\*\*" + N + rb"x\*\*;", re.M), rb"\1**[score removed]**;"),
    (re.compile(rb"(?<=\| )([A-Za-z0-9]+ attention) \*\*([0-9./]+)x\*\*; ([A-Za-z0-9]+ projection) approximately \*\*([0-9./]+)x\*\*\."), _spread),
    # section 6: agent reports
    (re.compile(rb"reports [a-z]+ place out of 300K-plus submissions, average \*\*" + N + rb"x\*\* over SGLang"),
     b"reports [placing removed] out of 300K-plus submissions, average **[removed]** over SGLang"),
    (re.compile(rb"reports \*\*" + N + rb" -> " + N + rb"x\*\*, approximately [a-z]+ place,"), b"reports **[scores removed]**, [placing removed],"),
    (re.compile(rb"a live rank of [0-9]+ and a final median-rerun rank of \*\*[0-9]+\*\*"), b"[placings removed]"),
    # references: titles that carry scores or placings
    (re.compile(rb"just took [0-9a-z]+ place in"), b"just took [placing removed] in"),
    (re.compile(rb"achieved an average " + N + rb"X speedup"), b"achieved an average [removed] speedup"),
    (re.compile(rb"decode layer " + N + rb" \(#[0-9]+/[0-9]+, overall\)[^\n]*?\(Nov [0-9]+\)\."), b"[scores and placings removed]."),
    (re.compile(rb"\*[0-9]+(?:st|nd|rd|th) of [0-9,]+ in a GPU kernel challenge"), b"*[placing removed] in a GPU kernel challenge"),
    (re.compile(rb"Peaked top [0-9]+ \(#[0-9]+\)\."), b"[placing removed]."),
    (re.compile(rb": decode layer [0-9.]+x, NVFP4 MoE [0-9.]+x, BF16 proj [0-9.]+x, prefill [0-9.]+x, attention [0-9.]+x vs SGLang;"), b": [reported speedups removed];"),
    (re.compile(rb"climbed up into [^\n]{0,40}\(#[0-9]+\) overall"), b"climbed up into [placing removed] overall"),
    (re.compile(rb"climbed back up to #[0-9]+ in the BF16 leaderboard"), b"climbed back up to [placing removed] in the BF16 leaderboard"),
    (re.compile(rb"I got to top [0-9]+-[0-9]+ with"), b"I got to [placing removed] with"),
    (re.compile(rb"Open Kernel Challenge top [0-9]+ kernels"), b"Open Kernel Challenge [placing removed] kernels"),
    (re.compile(rb"Got " + N + rb"\xc3\x97 vs SGLang"), b"Got [score removed] vs SGLang"),
    (re.compile(rb"Overall speedup: " + N + rb"\xc3\x97 over SGLang baseline \(" + N + rb" ms vs " + N + rb" ms\)\."), b"Overall speedup: [score removed]."),
]
