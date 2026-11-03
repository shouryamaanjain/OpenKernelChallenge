# Tonight's v148 recipe from the H200 [tune] lines: family verdicts over every result log present (families.py logic),
# then the mk_v148.py command that drops the families no bucket picked or kept within NEAR us, on the exp38 superset with
# the judge-informed incumbents. Prints the command; run it, validate (val_v144.sh), then score.
#   python3 scratch/runs33/auto_v148.py [--near 0.10]
import glob, os, re, subprocess, sys
NEAR = sys.argv[sys.argv.index('--near') + 1] if '--near' in sys.argv else '0.10'
R = 'scratch/runs31'
names = ['exp15b_chk', 'exp20_chk', 'exp23_chk', 'exp24_chk', 'exp25_chk', 'exp26_s', 'exp30_chk', 'exp31_chk',
         'exp32_chk', 'exp34_chk', 'exp37s_s', 'exp38s_s', 'exp30i_s', 'exp39_chk', 'exp40h_chk']
logs = [f"{R}/{n}.txt" for n in names if os.path.exists(f"{R}/{n}.txt") and '[tune]' in open(f"{R}/{n}.txt", errors='ignore').read()]
print('logs with [tune] lines:', [os.path.basename(l) for l in logs])
if not logs: sys.exit('no results yet')
out = subprocess.run(['python3', 'scratch/runs32/families.py'] + logs, capture_output=True, text=True, env=dict(os.environ, NEAR=NEAR)).stdout
print(out)
verdict = dict(re.findall(r'^(\w+)\s*: buckets seen .* -> (KEEP|drop)$', out, re.M))
FLAG = {'DGSTAG': '--drop-dgstag', 'MQSTAG': '--drop-mqstag', 'WQSTAG': '--drop-wqstag', 'OGSTAG': '--drop-ogstag',
        'WQXSTAG': '--drop-wqxstag', 'NEWRD': '--drop-new-shapes'}
BITS = {'UN4': 59, 'UNF': 60, 'ACC2': 61, 'EF': 62, 'TPL': None}
drop_flags = [FLAG[f] for f, v in verdict.items() if v == 'drop' and f in FLAG]
drop_bits = [str(BITS[f]) for f, v in verdict.items() if v == 'drop' and BITS.get(f) is not None]
if verdict.get('TPL') == 'drop': drop_bits += ['44', '45']
# base: exp39 (= exp38 + WR twins of qkv m=16 / unpooler m=1 / 8) when it is fully validated and its check ran
v39 = 'scratch/runs33/val_exp39.log'
v39ok = (os.path.exists(v39) and open(v39).read().count('candcheck: bad 0') >= 2 and 'nearcheck bad 0' in open(v39).read()
         and not re.search(r'FAIL|failed', open(v39).read()) and f"{R}/exp39_chk.txt" in logs)
WR39 = {13511073768459363, 13511073768461411, 13511073772603493, 13511073772605541}
def wr39_useful(path, near=float(NEAR)):
    # a new exp39 WR twin picked, or timed within NEAR of the pick, in a qkv m=16 / unpooler m=1 / m=8 [tune] line
    for ln in open(path, errors='ignore'):
        if not re.match(r'\[tune\] (qkv_gate m=16|unpooler m=1|unpooler m=8):', ln): continue
        ts = {int(c): float(t) for c, t in re.findall(r"\('rd', [\d, ]+?, (\d+)\) (\d+\.\d+)", ln.split(' | 2nd:')[0].split(' -> ')[0])}
        pick = re.search(r"-> \('rd', [\d, ]+?, (\d+)\)", ln)
        if pick and int(pick.group(1)) in WR39: return True
        if ts and any(c in WR39 and t <= min(ts.values()) + near + 1e-6 for c, t in ts.items()): return True
    return False
v39ok = v39ok and wr39_useful(f"{R}/exp39_chk.txt")
BASE = 'scratch/runs33/exp39.py' if v39ok else 'scratch/runs33/exp38.py'
BASE = os.environ.get('V148_BASE', BASE)   # e.g. scratch/runs33/exp40h.py if its unpooler m=32 head twin wins tonight
print('base:', BASE)
cmd = ['python3', 'scratch/runs32/mk_v148.py', BASE, 'scratch/runs33/sub_v148.py', 'muse_proj_v148',
       '--incumbents', 'scratch/runs33/incumbents2.py'] + (['--drop-bits', ','.join(drop_bits)] if drop_bits else []) + drop_flags
# prune hints (scratch/runs32/prune_hints_nov3.txt: never picked in 5-20 H200 runs, mean +0.25..+0.62 us), each mapped to
# its bucket in BASE; a hint is kept out of the drop list if any of tonight's [tune] lines picked it or timed it within NEAR
import ast
src = open(BASE).read(); k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
bcd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
tune = [ln for l in logs for ln in open(l, errors='ignore') if ln.startswith('[tune] ')]
def near_tonight(layer, m, c):
    for ln in tune:
        if not ln.startswith(f"[tune] {layer} m={m}:"): continue
        first = ln.split(' | 2nd:')[0].split(' -> ')[0]
        ts = [(t, float(v)) for t, v in re.findall(r"(\('[a-z0-9]+', .*?\)) (\d+\.\d+)(?= \||$)", first.split(': ', 1)[1])]
        pick = ln.rsplit(' -> ', 1)[-1].strip()
        if pick == str(c): return True
        tv = dict(ts)
        if str(c) in tv and tv[str(c)] <= min(tv.values()) + float(NEAR) + 1e-6: return True
    return False
prune = []
for ln in open('scratch/runs32/prune_hints_nov3.txt'):
    m_ = re.match(r"\s*(\(.*?\))\s+n\s+\d+\s+mean\s+\S+\s+picks 0 PRUNE", ln)
    if not m_: continue
    c = ast.literal_eval(m_.group(1))
    for (layer, mm), v in bcd.items():
        if c in v and not near_tonight(layer, mm, c): prune.append(f"{layer}:{mm}:{c}")
if prune: cmd += ['--drop-cands'] + prune
print('prune hints dropped:', len(prune))
print('verdicts:', verdict)
print('BUILD:', ' '.join(f'"{a}"' if (' ' in a or '(' in a) else a for a in cmd))
print('VALIDATE: docker exec okc bash -lc "cd /work/muse_bf16_proj && flock /work/.gpu.lock scratch/runs31/val_v144.sh scratch/runs33/sub_v148.py > scratch/runs33/val_v148.log 2>&1"')
print('SCORE: bash scratch/h200run.sh submit scratch/runs33/sub_v148.py v148_s')
