"""Make an mkxlab file crash-diagnosable on the judge: a progress line (flushed) before every variant's first launches
per seed, a sync after each eager launch, and per-rep event sync (at most two CUDA events alive, so a sticky error's
event-destructor warnings cannot flood the 16 KB log tail). usage: python scratch/xlab_dbgpatch.py in.py out.py"""
import sys
s = open(sys.argv[1]).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:80])
    s = s.replace(old, new)
rep("""            for _ in range(2):
                fn()
            torch.cuda.synchronize()
            if ref is None:""", """            print(f"xlab step {tag} bs={bs} s{seed} eager", flush=True)
            for _ in range(2):
                fn()
                torch.cuda.synchronize()
            print(f"xlab step {tag} bs={bs} s{seed} ok", flush=True)
            if ref is None:""")
rep("""        times = {t: [] for t in tags}
        for rep in range(40):
            for t in (tags if rep % 2 == 0 else tags[::-1]):
                flush.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); graphs[t][0].replay(); b.record()
                times[t].append((a, b))
        torch.cuda.synchronize()
        med = {t: statistics.median(a.elapsed_time(b) * 1e3 for a, b in v) for t, v in times.items()}""",
"""        times = {t: [] for t in tags}
        ev_a, ev_b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for rep in range(40):
            for t in (tags if rep % 2 == 0 else tags[::-1]):
                flush.sum()
                ev_a.record(); graphs[t][0].replay(); ev_b.record()
                ev_b.synchronize()
                times[t].append(ev_a.elapsed_time(ev_b) * 1e3)
        med = {t: statistics.median(v) for t, v in times.items()}""")
open(sys.argv[2], "w").write(s)
print("patched ->", sys.argv[2])
