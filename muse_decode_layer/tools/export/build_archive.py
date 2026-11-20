"""Pack everything not exported elsewhere into archive/attempts.tar.xz (xz -9, split into <90 MB parts) + MANIFEST.txt.
Excludes organiser files, third-party copies, builders of the dropped third-party port, build output, operational logs /
planning files, leaderboard snapshots, uncleaned notes, large csv and anything token-like. Notes that exist in a cleaned
form under ../notes are packed as that cleaned copy. usage: python3 build_archive.py
In the published repository the packed files were later unpacked: they are plain files under ../../archive/."""
import os, re, shutil, subprocess, sys, tempfile

SRC = '/home/ubuntu/okc-work/muse_decode_layer'
DEST = '/home/ubuntu/okc-history/src/muse_decode_layer/archive'
CLEANED = {'dev/research_prompt.md': os.path.join(DEST, '..', 'notes', 'research_prompt.md')}  # packed as the cleaned copy
os.chdir(SRC)
os.makedirs(DEST, exist_ok=True)

ORGANISER = {'TASK.md', 'AGENTS.md', 'reference.py', 'baseline.py', 'checks.py', 'cases.json', 'nvfp4.py'}
TOP_EXCLUDE = ORGANISER | {'RESEARCH.md', 'ATTN_HANDOFF.md'}          # notes/ holds the cleaned versions
# dead_keell: the builds of the dropped keell0renz port (kept separately; now in ../../archive/dev/dead_keell/)
DIR_EXCLUDE = {'__pycache__', '.claude', 'ext', 'dead_keell', 'cache', 'export',
               'repo_verify'}                                          # repo_verify: repo check scratch (organiser copies)
PORT_BUILDERS = {'build_v345.py', 'build_v346.py', 'build_v347.py', 'build_v348.py', 'build_v351.py', 'build_v353.py'}
BIN_EXT = ('.pyc', '.o', '.so', '.ninja', '.ninja_log', '.ninja_deps', '.ncu-rep', '.nsys-rep', '.sqlite', '.sass', '.lock', '.done')
OPS = re.compile(r'(jobids|_jobs\.txt|_plan|plan\d*\.txt|scored\.txt|submit|midnight|evening|at_reset|wait_|collect|launch_rest|'
                 r'resubmit|retry_|decide_|adopt_|poll_jobs|poll_any|run_oct2[78]|make_oct27|final_submit|scored_final)', re.I)
BOARD = re.compile(r'^lb_.*\.json$')                                   # leaderboard snapshots
SECRET = re.compile(r'(OKC_TOKEN|gh[op]_[A-Za-z0-9]{20,}|Bearer [A-Za-z0-9._-]{20,})')

files, skipped = [], {}
def skip(why, p):
    skipped.setdefault(why, []).append(p)

for root, dirs, fnames in os.walk('.'):
    dirs[:] = sorted(d for d in dirs if d not in DIR_EXCLUDE and not d.startswith('build_') and not d.endswith('_build')
                     and 'torch_extensions' not in d)
    for fn in sorted(fnames):
        p = os.path.normpath(os.path.join(root, fn))
        if root == '.' and fn in TOP_EXCLUDE:
            skip('organiser / notes', p); continue
        if fn.endswith(BIN_EXT) or 'lock' == fn:
            skip('build output', p); continue
        if fn in PORT_BUILDERS:
            skip('third-party-derived (dropped code)', p); continue
        if fn.startswith('aly_layer') or fn.startswith('xk_layer'):
            skip('third-party copy', p); continue
        if BOARD.match(fn):
            skip('leaderboard snapshots', p); continue
        if OPS.search(fn) and not fn.startswith('ab') and not fn.startswith('sub_'):
            skip('operational', p); continue
        sz = os.path.getsize(p)
        if fn.endswith('.csv') and sz > 5 * 2**20:
            skip('csv > 5 MB', p); continue
        if sz > 60 * 2**20:
            skip('> 60 MB', p); continue
        if sz < 3 * 2**20:
            try:
                if SECRET.search(open(p, errors='ignore').read()):
                    skip('secret-like content', p); continue
            except Exception:
                pass
        files.append(p)

assert not any(p.startswith('-') for p in files)
# similar files next to each other compresses best: sort by (directory, name)
files.sort(key=lambda p: (os.path.dirname(p), p))
with open(os.path.join(DEST, 'MANIFEST.txt'), 'w') as fh:
    fh.write('\n'.join(files) + '\n')
stage = tempfile.mkdtemp()
for rel, src in CLEANED.items():
    assert rel in files, rel
    os.makedirs(os.path.join(stage, os.path.dirname(rel)), exist_ok=True)
    shutil.copyfile(src, os.path.join(stage, rel))
pack = [p for p in files if p not in CLEANED] + ['-C ' + stage] + [p for p in files if p in CLEANED]
lst = os.path.join(stage, '.filelist')
open(lst, 'w').write('\n'.join(pack) + '\n')
for why, ps in skipped.items():
    print('skipped', why, len(ps))
print('packing', len(files), 'files, %.0f MB raw' % (sum(os.path.getsize(p) for p in files) / 2**20))
for old in os.listdir(DEST):
    if old.startswith('attempts.tar.xz'):
        os.remove(os.path.join(DEST, old))
tarp = os.path.join(DEST, 'attempts.tar.xz')
subprocess.run('tar --owner=0 --group=0 --numeric-owner -cf - -T %s | xz -9 -T8 > %s' % (lst, tarp), shell=True, check=True)
shutil.rmtree(stage)
subprocess.run('cd %s && split -b 90M -d attempts.tar.xz attempts.tar.xz.part && rm attempts.tar.xz' % DEST, shell=True, check=True)
open(os.path.join(DEST, 'skipped_categories.txt'), 'w').write(''.join('%s: %d files\n' % (k, len(v)) for k, v in skipped.items()))
print(sorted(os.listdir(DEST)))
