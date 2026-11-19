"""extra lattice features for partial-substitution proposals: re-walk after the chain's fork token (rew) and the
second occurrence's continuation (c2). Writes feat2.pkl keyed by record name."""
import glob, os, pickle, sys, time
import numpy as np
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b115")
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b127/policy-search")
from analyze import load as load_prompt_dumps  # noqa
import common as C
from build import cont, PROMPT, FRESH

P, F = C.load()
byname = {r['name']: r for r in P + F}


def softmax(z):
    z = z.astype(np.float64) - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)


def path_E(cand, scores, toks, start_prev=0):
    """lattice conditionals along an explicit token path (7 tokens); 0 once the path leaves the lattice."""
    p = np.zeros(7); prev = 0; alive = True
    for j in range(7):
        pr = softmax(scores[j, prev, :])
        hit = np.nonzero(cand[j] == toks[j])[0]
        if not alive or len(hit) == 0:
            alive = False; continue
        ci = int(hit[0]); p[j] = pr[ci]; prev = ci
    return p


def extra(r, cand, scores, drafts):
    N = len(r['m']); a_ = r['agree']; seq = r['seq']; pos = r['pos']
    out = dict(rewE=np.zeros(N), rew3=np.zeros(N), c2E=np.zeros(N), c2f=np.zeros(N), cE=np.zeros(N), wE=np.zeros(N))
    for k in range(N):
        a = int(a_[k])
        if r['m'][k] < 3 or a >= 7:
            continue
        # rew path
        rew = list(drafts[k]); ch = list(r['ch'][k])
        hit = np.nonzero(cand[k, a] == ch[a])[0]
        if len(hit):
            rew[a] = ch[a]; prev = int(hit[0])
            for j in range(a + 1, 7):
                prev = int(scores[k, j, prev, :].argmax()); rew[j] = int(cand[k, j, prev])
        pr = path_E(cand[k], scores[k], rew)
        out['rewE'][k] = np.cumprod(pr).sum(); out['rew3'][k] = np.prod(pr[a:a + 3])
        occ = r['occ'][k]
        if occ is not None and len(occ[2]) >= 2:
            i2 = int(pos[k]) - occ[2][1]
            c2 = cont(seq, i2, int(pos[k]))
            pc = path_E(cand[k], scores[k], c2)
            out['c2E'][k] = np.cumprod(pc).sum(); out['c2f'][k] = pc[a]
    return out


t0 = time.time()
X = {}
for d in load_prompt_dumps(PROMPT):
    r = byname[d['name']]
    X[d['name']] = extra(r, d['cand'].astype(np.int64), d['scores'], d['drafts'])
for f in sorted(glob.glob(os.path.join(FRESH, '*.npz'))):
    name = os.path.basename(f)[:-4]; conv_part, turn = name.rsplit('_', 1); conv = conv_part.split('__', 1)[1]
    z = np.load(f); o = np.argsort(z['pos'])
    r = byname[f'{conv}/{turn}']
    X[r['name']] = extra(r, z['cand'][o].astype(np.int64), z['scores'][o], z['drafts'][o])
pickle.dump(X, open('/home/ubuntu/okc-work/serving/research/b127/policy-search/feat2.pkl', 'wb'))
print(f'done {time.time()-t0:.0f}s')
