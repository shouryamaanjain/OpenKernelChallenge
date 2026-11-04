# harness-only: XM + trace + per-flush timing: g_trc[cta][62][2*nf] = flush start (tid0), [2*nf+1] = flush end
import os, importlib.util
def _load(n):
    spec = importlib.util.spec_from_file_location(n, os.path.join(os.path.dirname(os.path.abspath(__file__)), n + ".py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def patch(cu):
    cu = _load("v_trace").patch(cu)
    a = "auto flush = [&](int rb) { if constexpr (XM) xm_sum(); fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };"
    assert cu.count(a) == 1
    cu = cu.replace(a, "auto flush = [&](int rb) { if constexpr (XM) xm_sum(); if (tid == 0 && nf < 2) TRC(62, 2 * nf); fl_stage<TN>(d, fl, rb, nf, tid, wg, wi, lane); if (tid == 0 && nf < 2) TRC(62, 2 * nf + 1); nf++; };")
    return cu
