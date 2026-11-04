import subprocess, sys
S1 = ["D1F_DT=True", "L1_SPEC_FULL=True", "Q_QPD=5", "LEAN_D1S_VAR=7", "HS_DT=False", "HS_FB=True", "L1_SPEC_FULL=True;D1F_DT=True"]
S2 = ["G3_F1=True", "G3_DEEP_PD8=True", "D1F_DT=False", "Q_QPD=6", "Q_BAL_GAP=16", "Q_QPD=7", "Q_BAL_GAP=32"]
S3 = ["HS_HSU_B={16: 8, 32: 8}", "SLIDE_ST3=(16,)", "G3_WS_BATCHES=(16, 32)", "HS_DT=True", "LEAN_D1S_VAR=2", "HS_HSU=16", "G3_F1=True;G3_DEEP_PD8=True"]
plan = [("s1", S1, 10), ("s2", S2, 10), ("s3", S3, 9)]
n = 163
for name, cols, reps in plan:
    for r in range(reps):
        order = cols[r % 7:] + cols[:r % 7]
        if r >= 7: order = order[::-1]
        out = f"sub_ab{n}.py"
        args = ["python3", "scratch/make_ab.py", out, "sub_v592.py"] + ["cfg=A:" + c for c in order]
        res = subprocess.run(args, capture_output=True, text=True)
        print(n, name, r, res.stdout.strip(), res.stderr.strip()[:200])
        n += 1
