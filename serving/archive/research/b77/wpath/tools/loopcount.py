#!/usr/bin/env python3
"""loopcount.py TSV START_ADDR END_ADDR NSTAGES [LABEL]
Count the SASS instructions of one loop body [START, END] (hex addresses, inclusive) of a li_extract.py listing
by category, per loop iteration and per stage (NSTAGES stages per iteration). Classification is by opcode and
immediates (line info is only used to split descriptor moves from other moves):
  dequant   HMUL2 / HFMA2, PRMT, SHF.L.W (funnel shift), LOP3 with 0x81c081c0 / 0x1b001b, IMAD by 0x1084,
            IMAD + 0x70007000 (scale2), IMAD.MOV 0x100010 (scale2 multiplier constant)
  hgmma     HGMMA (gsb0 = last of a commit group: the commit has no instruction of its own)
  fence     WARPGROUP.ARRIVE (wgmma.fence)
  wait      WARPGROUP.DEPBAR (wgmma.wait_group)
  desc      R2UR, IMAD.MOV 0x10 (descriptor high word), VIADD/IADD3 at the descriptor lines
  barrier   SYNCS.* (mbarrier), BAR.*, WARPSYNC
  lds / sts LDS*, LDSM / STS*
  local     LDL / STL (spills)
  other     everything else (address, loop, parity, branch), listed by opcode
Also reports the highest general register index used in the range."""
import collections
import re
import sys

tsv, a0, a1, nst = sys.argv[1], int(sys.argv[2], 16), int(sys.argv[3], 16), int(sys.argv[4])
label = sys.argv[5] if len(sys.argv) > 5 else ""
DESC_LINES = re.compile(r"^(E:1500|E:1499|E:1418|E:1417|P:285|P:262|P:280)")


def cat(ins, loc):
    op = ins.split()[0]
    if op.startswith("@"):
        op = ins.split()[1]
    base = op.split(".")[0]
    if base == "HGMMA":
        return "hgmma"
    if op.startswith("WARPGROUP.ARRIVE"):
        return "fence"
    if op.startswith("WARPGROUP.DEPBAR"):
        return "wait"
    if base in ("SYNCS", "BAR", "WARPSYNC"):
        return "barrier"
    if base in ("LDS", "LDSM"):
        return "lds"
    if base == "STS":
        return "sts"
    if base in ("LDL", "STL"):
        return "local"
    if base in ("HMUL2", "HFMA2", "PRMT"):
        return "dequant"
    if base == "SHF" and ".W." in op:
        return "dequant"
    if base == "LOP3" and ("0x81c081c0" in ins or "0x1b001b" in ins):
        return "dequant"
    if base == "IMAD" and ("0x1084" in ins or "0x70007000" in ins or "0x100010" in ins):
        return "dequant"
    if base == "R2UR":
        return "desc"
    if op == "IMAD.MOV.U32" and ins.rstrip().endswith(", 0x10"):
        return "desc"
    if base in ("VIADD", "IADD3", "IMAD") and DESC_LINES.match(loc or ""):
        return "desc"
    return "other"


rows = []
for line in open(tsv):
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 2:
        continue
    a = int(parts[0], 16)
    if a0 <= a <= a1:
        rows.append((a, parts[1], parts[2] if len(parts) > 2 else ""))
c = collections.Counter()
other = collections.Counter()
gsb0 = 0
maxr = -1
bras = []
for a, ins, loc in rows:
    k = cat(ins, loc)
    c[k] += 1
    if k == "other":
        op = ins.split()[0]
        if op.startswith("@"):
            op = ins.split()[1]
        other[op] += 1
    if "HGMMA" in ins and "gsb0" in ins:
        gsb0 += 1
    if "BRA" in ins:
        bras.append(f"{a:x} {ins}")
    for r in re.findall(r"\bR(\d+)\b", ins):
        maxr = max(maxr, int(r))
n = len(rows)
order = ["dequant", "hgmma", "fence", "wait", "desc", "barrier", "lds", "sts", "local", "other"]
print(f"== {label} range {a0:x}..{a1:x}: {n} instructions, {nst} stage(s) per iteration, max register R{maxr}")
print(f"{'category':10s} {'per iter':>9s} {'per stage':>10s} {'per k-step':>11s}")
for k in order:
    print(f"{k:10s} {c[k]:9d} {c[k] / nst:10.2f} {c[k] / nst / 8:11.2f}")
print(f"{'total':10s} {n:9d} {n / nst:10.2f} {n / nst / 8:11.2f}")
print(f"commit groups (HGMMA ... gsb0) per iter: {gsb0}")
print("other by opcode: " + ", ".join(f"{o} {v}" for o, v in other.most_common()))
print("branches: " + " | ".join(bras))
