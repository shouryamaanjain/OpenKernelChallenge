"""Export the muse_decode_layer work into the team repo folder (layout: /home/ubuntu/openKernelChallenge/.layout.md).
Writes only inside DEST. Never copies organiser files, harness, ext_repos, third-party copies, code derived from another public repository (dropped),
build output, operational logs, or secrets. usage: python3 export_repo.py SCRATCH_DIR"""
import ast, csv, datetime, json, os, re, shutil, subprocess, sys, tarfile

SRC = '/home/ubuntu/okc-work/muse_decode_layer'
DEST = '/home/ubuntu/openKernelChallenge/muse_decode_layer'
SCR = sys.argv[1]
os.chdir(SRC)


def mk(*p):
    d = os.path.join(DEST, *p)
    os.makedirs(d, exist_ok=True)
    return d


def cp(src, *dst):
    out = os.path.join(DEST, *dst)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    shutil.copyfile(src, out)
    return out


# ------------------------------------------------------------------ jobs (results/submissions.csv)
rows = json.load(open(os.path.join(SCR, 'jobs_rows.json')))
VERSION_OF = {  # submission.py runs whose version RESEARCH.md records (the file was edited in place)
    '0511c1d79d5b452f': 'sub_v18.py', 'c0a2cae66dd14530': 'sub_v20.py', 'ba9b8be4eeee4ad1': 'sub_v27.py',
    'ab00737b7951468a': 'sub_v33.py', 'c5770718797d4853': 'sub_v50.py', 'd78a3ec064414680': 'sub_v55.py',
    'a6d6ea562215427c': 'sub_v56.py', '38500036d4834047': 'sub_v90.py', '0f427a31083a49ba': 'sub_v91.py',
    'da71d9ee10374a32': 'sub_v115.py', '377b04656ad448ac': 'sub_v124.py', '28d462adfd384a5c': 'sub_v130.py',
    '53693f92225244ea': 'sub_v161.py', 'fef12d9f27054da9': 'sub_v180.py', '8876cefe10e54892': 'sub_v184.py',
    '2861a28002984169': 'sub_final.py', 'e1673a407eb049ea': 'sub_final2.py'}
BOARD = 'c4cd57530528406b'
CLEAN = '2081c2f5057d43b7'


def note(r):
    f = r['file'] or ''
    j = r['job_id']
    n = []
    if j == BOARD:
        n.append('board entry at close (contains the adopted A7 SPEC mode, see README integrity notes)')
    if j == CLEAN:
        n.append('best SPEC-free final')
    if r['withdrawn']:
        n.append('withdrawn (superseded board run)')
    if r['status'] == 'duplicate':
        n.append('duplicate of an earlier identical submission')
    if r['status'] == 'failed' or (r['passed'] is False):
        n.append('failed: ' + (r['error'] or 'see log')[:100].replace('\n', ' '))
    if r['job_id'] in VERSION_OF:
        n.append('submitted as submission.py = ' + VERSION_OF[r['job_id']])
    base = os.path.splitext(f)[0]
    if re.match(r'sub_ab\d+', base):
        n.append('in-layer paired A/B probe (variants timed inside prepare)')
    elif re.match(r'sub_tl', base):
        n.append('per-kernel timeline probe')
    elif re.match(r'sub_m8', base):
        n.append('moe8 stamp / trace probe')
    elif re.match(r'sub_final', base):
        n.append('final candidate')
    return '; '.join(n)


mk('results')
with open(os.path.join(DEST, 'results', 'submissions.csv'), 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['job_id', 'kind', 'file', 'utc_time', 'speedup', 'passed', 'withdrawn', 'note'])
    for r in rows:
        w.writerow([r['job_id'], r['kind'], r['file'] or '(unrecorded)', r['utc'],
                    '' if r['speedup'] is None else '%.4f' % r['speedup'], '' if r['passed'] is None else str(bool(r['passed'])).lower(),
                    str(bool(r['withdrawn'])).lower(), note(r)])

# ------------------------------------------------------------------ milestones
best, ms = 0, []
for r in rows:
    if r['kind'] == 'submit' and r['passed'] and r['speedup'] and r['status'] == 'done' and r['speedup'] > best:
        best = r['speedup']
        ms.append(r)
SKIP = {'sub_v55.py', 'sub_v90.py', 'sub_v180.py', 'sub_v194.py', 'sub_ab41.py', 'sub_ab44.py', 'sub_ab60.py',
        'sub_v274r4.py', 'sub_final38l.py', 'sub_tlpq.py'}
mk('milestones')
included, k = [], 0
for r in ms:
    f = VERSION_OF.get(r['job_id'], r['file'])
    r['src'] = f
    if f in SKIP or not os.path.exists(f):
        r['inc'] = ''
        continue
    k += 1
    name = '%02d_%s' % (k, f)
    cp(f, 'milestones', name)
    r['inc'] = name
    included.append(r)
with open(os.path.join(DEST, 'milestones', 'README.md'), 'w') as fh:
    fh.write('# Milestones\n\nEvery scored run that set a new best for this team, in time order (35 runs). '
             '25 of them are included here as `NN_<file>.py`; the skipped ones are near-duplicate steps of an included '
             'version and are in `../archive/`. Early runs were submitted from `submission.py`, edited in place; their '
             'saved iteration (`sub_vNN.py`) is the version the research log names for that score.\n\n'
             '| # | UTC | job | score | source | included as |\n|---|---|---|---|---|---|\n')
    for i, r in enumerate(ms, 1):
        fh.write('| %d | %s | `%s` | %.4f | %s | %s |\n' % (i, r['utc'], r['job_id'], r['speedup'], r['src'],
                                                         ('`%s`' % r['inc']) if r['inc'] else '(archive)'))
    fh.write('\nScores are single judge runs (node-to-node variation is about +-1.5%). From `NN_sub_final2.py` on, the files '
             'embed the third-party A7 attention including its SPEC mode (see the top-level README, integrity notes); '
             '`final/submission_clean.py` removes it.\n')

# ------------------------------------------------------------------ final
cp('sub_final56.py', 'final', 'submission.py')
cp('sub_final62f.py', 'final', 'submission_clean.py')

# ------------------------------------------------------------------ results/profiles for milestone + final jobs
mk('results', 'profiles')
want = {r['job_id'] for r in included} | {BOARD, CLEAN}
for f in sorted(os.listdir('profiles')):
    m = re.search(r'([0-9a-f]{16})\.txt$', f)
    if m and m.group(1) in want:
        cp(os.path.join('profiles', f), 'results', 'profiles', f)

# ------------------------------------------------------------------ kernels (embedded sources of the clean final)
KMAP = {'CUDA_SRC': ('layer_core.cu', 'ours: dense GEMVs (wgemm / wgemmc 12-bit), o-proj (incl. OFK ring), boundaries (bnd4/5/7, bnd4z), moeprep, z-mode unpooler'),
        'CPP_SRC': ('layer_core_bindings.cpp', 'ours: C++ declarations / pybind list for layer_core.cu'),
        'MOE8_SRC': ('moe8_t1_moe.cu', 'ours: T = 1 fused MoE (in-kernel routing, NVFP4 W13 + SwiGLU + W2, cluster-pair exchange)'),
        'MOE_SRC': ('moe_apath_t2_16.cu', 'team (muse_moe_w4a16 work): T 2-16 MoE "A path"'),
        'UK_SRC': ('uk_12bit_gemv.cu', 'ours / team (muse_bf16_proj work): 12-bit lossless BF16 row / wq GEMVs'),
        'PJ_SRC': ('pj_gemv.cu', 'team (muse_bf16_proj work): projection GEMVs'),
        'PX_SRC': ('px_large_t.cu', 'team (muse_bf16_proj work): T >= 128 projection kernels'),
        'ATTN_SRC': ('attention.cu', 'team (muse_attention_decode work): split-KV decode / verify attention'),
        'LV_SRC': ('lean_attention.cu', 'team (muse_attention_decode work): lean q_len-8 attention'),
        '_A7_ATT7_CUDA_SRC': ('third_party_a7_attention.cu', 'THIRD PARTY (Apache-2.0), alygg77/okc-muse-spark-kernels decode attention (A7), embedded with its notices; SPEC modes not instantiated in this final'),
        '_X_CUDA_SRC': ('third_party_xmoe.cu', 'THIRD PARTY (Apache-2.0), alygg77/okc-muse-spark-kernels T >= 17 MoE (XMOE), embedded with its notices; our patches (cost tables, finisher) on top')}
mk('kernels')
tree = ast.parse(open('sub_final62f.py').read())
krows = []
for n in tree.body:
    if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
        for tg in n.targets:
            if isinstance(tg, ast.Name) and tg.id in KMAP:
                fn, desc = KMAP[tg.id]
                with open(os.path.join(DEST, 'kernels', fn), 'w') as fh:
                    fh.write(n.value.value)
                krows.append((fn, tg.id, len(n.value.value), desc))
with open(os.path.join(DEST, 'kernels', 'README.md'), 'w') as fh:
    fh.write('# Kernels\n\nThe CUDA / C++ sources embedded as strings in `final/submission_clean.py`, extracted verbatim. '
             'They are compiled at `prepare()` time with `torch.utils.cpp_extension.load_inline` (sm_90a). The release '
             'tooling stripped comments and dead `#ifdef` branches to keep the submission under 1 MB; commented versions of '
             'the same kernels are in earlier iterations in `../archive/`.\n\n| file | variable in submission | bytes | origin / contents |\n|---|---|---|---|\n')
    for fn, var, nb, desc in krows:
        fh.write('| `%s` | `%s` | %d | %s |\n' % (fn, var, nb, desc))
    fh.write('\n"team" = written by this team\'s other workstreams (the sibling problem folders of this repo) and integrated here.\n')

# ------------------------------------------------------------------ tools
TOOLS = {
    'validation': ['run_judge.py', 'qfx.sh', 'robust_sweep.py', 'robust_sweep2.py', 'seed_robust.py', 'qlen_sweep.py', 'big_sweep.py',
                   'nearby.py', 'check_shapes.py', 'one_case.py', 'one_bench.py', 'cmp_out.py', 'cmp_profiles.py', 'robust_ctx.py'],
    'ab_probes': ['mk_probe_px0.py', 'make_ab288.py', 'make_ab_layer.py', 'make_ab_self.py', 'ab_results.py', 'ab_summary.py'],
    'timeline_profiling': ['make_tl.py', 'make_tl_pt.py', 'make_tlv.py', 'make_tlw.py', 'tl_local.py', 'tl_any.py', 'tl_table.py', 'timeline.py',
                           'kprof.py', 'kprof2.py', 'kprof_emu.py', 'kprof_emu_wgs.py', 'm8stage.py', 'make_m8il.py', 'make_m8il2.py', 'make_m8p.py',
                           'ncu_one.py', 'ncu_moe.py', 'ncu_gemv.py', 'ncu_attn.py', 'ncu_xmoe.py', 'sass.sh', 'sass_cmp.py', 'sass_sizes.py',
                           'ptxas_check.py', 'regcheck.py', 'spillcheck.py', 'xmoe_stamps.py'],
    'release': ['release.py', 'release2.py', 'release3.sh', 'pystrip.py', 'deadstrip.py', 'unif.py', 'strip_lt.py', 'strip_lts_cpp.py',
                'strip_ofk_nonring.py', 'strip_file.py', 'drop_src.py', 'set_knobs.py', 'mk_final60.py', 'mk_final62.py', 'mk_final62b.py'],
    'stress': ['pq0_stress.py', 'm8br_stress.py', 'm8rr_stress.py', 'moe8_stress.py', 'wstep8_stress.py'],
    'patches': ['patch_upf2.py', 'patch_m8br.py', 'patch_m8br2.py', 'patch_m8lf.py', 'patch_m8ns.py', 'patch_m8ps.py', 'patch_inael_layer.py',
                'patch_tknobs.py', 'dl_uzp_patch.py', 'dl_m8zd_patch.py', 'dl_ofkp_patch.py', 'dl_otier_patch.py', 'patch_layer_mppf2.py',
                'mk_a7c32.py', 'mk_pkd1f.py'],
    'routing': ['route_stats.py', 'route_seeds.py', 'route_judge.py', 'probe_routing.py'],
    'microbench': ['mb_atomic.py', 'mb_pattern.py', 'mb_pf.py', 'mb_pr.py', 'mb_small.py', 'mb_stream.py', 'mb_tiny.py', 'mb_var.py',
                   'mb_xstage.py', 'stream_mb.py', 'gemv_mma.py', 'gemv_tma.py', 'gemm_bench.py', 'gemm_mb.py', 'wg_bench.py', 'dg_bench.py',
                   'blas_bench.py', 'pipe_mb.py', 'moe_mb.py', 'mt_mb.py'],
}
tool_list = []
for sub, names in TOOLS.items():
    for nm in names:
        p = os.path.join('dev', nm)
        if os.path.exists(p):
            cp(p, 'tools', sub, nm)
            tool_list.append(os.path.join(sub, nm))
for nm in ('clean_notes.py', 'export_repo.py'):
    cp(os.path.join('dev', 'export', nm), 'tools', 'export', nm)
    tool_list.append(os.path.join('export', nm))
with open(os.path.join(DEST, 'tools', 'README.md'), 'w') as fh:
    fh.write('# Tools\n\nOur own scripts, copied from `dev/`. Most assume the local container layout (`/work/muse_decode_layer`, '
             'the shared harness at the repo root mounted as `/work/harness`) and an H100 or H200. Folders:\n\n'
             '- `validation/`: the local judge replica (`run_judge.py`: same tests, cold-L2 CUDA-graph timing), `qfx.sh` (the full '
             'pre-submit gate: 13 tests, nearby-shape sweep, 32 seeds, q_len and big-shape sweeps), shape and seed sweeps.\n'
             '- `ab_probes/`: in-layer paired A/B probes. `mk_probe_px0.py SRC OUT VARIANTS SHAPES` builds a judge-submittable file '
             'that times every variant (module globals) against two identical-code controls inside `prepare()`.\n'
             '- `timeline_profiling/`: per-kernel globaltimer timelines, clock64 stage stamps, ncu / SASS helpers.\n'
             '- `release/`: size tooling to keep the single-file submission under 1 MB (comment strip, dead-code strip, unifdef) and final builders.\n'
             '- `stress/`: repeated-launch correctness stress for specific kernels.\n'
             '- `patches/`: knob-gated patch scripts used for the last experiments (each documented in its docstring).\n'
             '- `routing/`: judge-like routing statistics (experts per load, hot-expert share).\n'
             '- `microbench/`: standalone memory / GEMV / atomic microbenchmarks.\n'
             '- `export/`: the scripts that built this folder.\n\n'
             'One-off builders (`build_vNNN.py`, `make_abNNN.py`, `mk_*`) and logs are in `../archive/`.\n')

# ------------------------------------------------------------------ notes
mk('notes')
CLEANER = os.path.join(SRC, 'dev', 'export', 'clean_notes.py')
def clean(src, dst):
    out = os.path.join(DEST, 'notes', dst)
    subprocess.run([sys.executable, CLEANER, src, out], check=True, capture_output=True)
    return out
r_out = clean('RESEARCH.md', 'RESEARCH.md')
t = open(r_out).read()
t = t.replace('- Nov 5 07:30 UTC FINAL: board entry final56 2.3575 (c4cd5753, contains A7 SPEC; Final clean code sub_final62f.py (2.3329).',
              '- Nov 5 07:30 UTC final state: the board entry is final56 2.3575 (c4cd5753; contains the adopted A7 SPEC mode); the final\n'
              '  SPEC-free code is sub_final62f.py (2.3329).')
open(r_out, 'w').write(t)
clean('ATTN_HANDOFF.md', 'handoff_attention.md')
clean('/home/ubuntu/okc-work/muse_moe_w4a16/MOE_HANDOFF.md', 'handoff_moe.md')
clean('dev/moe8_notes.md', 'moe8_notes.md')
clean('dev/research_prompt.md', 'research_prompt.md')

print('done: final, milestones (%d), kernels (%d), tools (%d), results (%d rows), notes' % (len(included), len(krows), len(tool_list), len(rows)))
