# rqzc S=8 zero-free (router4): <base generator> + RQ_ZC_LIST = src/rq.cu's default list + the zero-free S=8 / cluster-8 /
# MINB 2 configs (1, 8, 16, 4, 0, 1, 2) and (2, 8, 16, 4, 0, 1, 2) (OPT 0: split_nz form, never fails on held-out weights).
# usage (as GEN): GEN=make_rqzc8.py RQZC8_BASE=<base> python3 scratch/make_from_cands.py vNN cands.txt
import os, re, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('RQZC8_BASE', 'agent_router4/make_rtz.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()
rq = open(root + 'src/rq.cu').read()
m = re.search(r'#ifndef RQ_ZC_LIST[^\n]*\n#define RQ_ZC_LIST (.*?)\n#endif', rq, re.S)
assert m, 'RQ_ZC_LIST default not found'
lst = m.group(1).replace('\\\n', ' ')
lst = ' '.join(lst.split()) + ' X(1, 8, 16, 4, 0, 1, 2) X(2, 8, 16, 4, 0, 1, 2)'
k = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
s = s[:k] + '\n#define RQ_ZC_LIST ' + lst + '\n' + s[k:]
open(root + out, 'w').write(s)
print("rqzc8: RQ_ZC_LIST + zero-free S=8 configs")
