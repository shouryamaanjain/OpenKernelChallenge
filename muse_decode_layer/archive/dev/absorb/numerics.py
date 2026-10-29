# Numerics check for absorbing the o-proj into the pooler/router (T <= 32 front):
#   p = r2 * (P_s + r1 * P_a),  P_s = pooler @ bf16((1+w) a1 s),  P_a = bf16(M) @ og,  M = pooler diag((1+w) b1) W_o
# vs the current path (h = bf16(rms(s1)(1+w)), p = pooler @ h) and the FP32 reference.
import sys, torch
sys.path.insert(0, "/work/muse_decode_layer")
import reference as R
torch.manual_seed(0)
dev = "cuda"
W = R.generate_weights(5353, device=dev)
a1, b1 = R.residual_coefficients(W["attn_residual_gate"])
g = 1.0 + W["pre_ffn_norm"].float()
Wo = W["o"].float()                     # [8192, 1024]
pool = W["pooler"].float()               # [4096, 8192]
rout = W["router"].float()               # [256, 8192]
gb = g * b1
M = (pool * gb[None, :]) @ Wo            # [4096, 1024]
Rm = (rout.double() * gb.double()[None, :]) @ Wo.double()   # [256, 1024]
Mb = M.to(torch.bfloat16)
Rhi = Rm.float().to(torch.bfloat16); Rlo = (Rm - Rhi.double()).float().to(torch.bfloat16)
print("M rows/cols", M.shape, "M bf16 rel err", ((Mb.float() - M).norm() / M.norm()).item())
def rel(x, y): return ((x - y).norm() / y.norm()).item()
for case in [dict(batch=1, ctx=80000, layer="sliding", dist="soft", page=1), dict(batch=1, ctx=80000, layer="full", dist="soft", page=1),
             dict(batch=1, ctx=80000, layer="sliding", q_len=8, dist="soft", page=1), dict(batch=16, ctx=20000, layer="sliding", spread="agentic", dist="soft", page=1),
             dict(batch=32, ctx=20000, layer="sliding", spread="agentic", dist="soft", page=1), dict(batch=3, ctx=6000, layer="full", q_len=8, dist="outliers")]:
    for seed in (1, 2):
        d = R.generate_input(seed=seed, **case)
        o, _, _ = R._attention(d, d["attn_input"].float(), W)          # FP32 gated attention output [T, 1024]
        s = d["stream"].float()
        # reference (FP32 everywhere)
        a = o @ Wo.T
        s1 = a1 * s + b1 * R._rms(a, R.POST_NORM_EPS)
        h = R._rms(s1) * g
        p_ref = h @ pool.T
        lg_ref = h.double() @ rout.double().T
        # current kernel path: og bf16, a fp32, h bf16, p = pooler(bf16) @ h(bf16)
        ogb = o.to(torch.bfloat16).float()
        a_c = ogb @ W["o"].float().T
        s1_c = a1 * s + b1 * R._rms(a_c, R.POST_NORM_EPS)
        h_c = (R._rms(s1_c) * g).to(torch.bfloat16).float()
        p_cur = h_c @ pool.T
        lg_cur = h_c.double() @ rout.double().T
        # absorbed path
        B1 = (g * a1 * s).to(torch.bfloat16).float()
        Ps = B1 @ pool.T
        Pa = ogb @ Mb.float().T
        Ls = B1.double() @ rout.double().T
        La = ogb.double() @ (Rhi.double() + Rlo.double()).T
        m0 = a_c.pow(2).sum(-1, keepdim=True); m1 = (a1 * s).pow(2).sum(-1, keepdim=True)
        m2 = (a1 * s * b1 * a_c).sum(-1, keepdim=True); m3 = (b1 * a_c).pow(2).sum(-1, keepdim=True)
        r1 = torch.rsqrt(m0 / 8192 + R.POST_NORM_EPS)
        r2 = torch.rsqrt((m1 + 2 * r1 * m2 + r1 * r1 * m3) / 8192 + R.RMS_EPS)
        p_abs = r2 * (Ps + r1 * Pa)
        lg_abs = r2.double() * (Ls + r1.double() * La)
        # routing agreement (top 8 of biased sigmoid scores)
        bias = W["router_bias"].float()
        def top(lg): return (torch.sigmoid(lg.float() * R.ROUTER_MULTIPLIER) + bias).topk(8, dim=-1).indices.sort(-1).values
        agree_cur = (top(lg_cur) == top(lg_ref)).float().mean().item(); agree_abs = (top(lg_abs) == top(lg_ref)).float().mean().item()
        print(f"{str(case)[:70]:70s} s{seed} T={s.shape[0]:3d} p rel: cur {rel(p_cur, p_ref):.2e} abs {rel(p_abs, p_ref):.2e} | "
              f"logits rel: cur {rel(lg_cur, lg_ref):.2e} abs {rel(lg_abs, lg_ref):.2e} | top8 agree cur {agree_cur:.3f} abs {agree_abs:.3f}")
