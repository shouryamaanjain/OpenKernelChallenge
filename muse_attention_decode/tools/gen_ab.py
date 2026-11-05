import subprocess
S = ["D1F_DT=True", "Q_QPD=5", "L1_SPEC_FULL=True", "G3_WS_BATCHES=(16, 32)", "D1F_DT=True;L1_SPEC_FULL=True", "HS_DT=True", "G3_DEEP_PD8=False"]
n = 195
for r in range(10):
    order = S[r % 7:] + S[:r % 7]
    if r >= 7: order = order[::-1]
    out = f"sub_ab{n}.py"
    res = subprocess.run(["python3", "scratch/make_ab.py", out, "sub_v596.py"] + ["cfg=A:" + c for c in order], capture_output=True, text=True)
    print(n, res.stdout.strip())
    n += 1
