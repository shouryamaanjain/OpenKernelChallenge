# v92 generator: v91 chain (agent_router3/make_rtx.py on make_v90.py) + rd MINI host side (code bit 35: 128 CTAs x (16-row
# strip + 2 escape-free mini rows) for qkv; src/rd.cu code_opt, scratch/bal/mini.py).
# usage (as GEN): GEN=make_v92.py python3 scratch/make_from_cands.py vNN cands.txt
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
subprocess.run(['python3', root + 'scratch/agent_router3/make_rtx.py', out, cands], check=True, cwd=root)
s = open(root + out).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:90], s.count(old))
    s = s.replace(old, new)


mini_src = open(root + 'scratch/bal/mini.py').read().split('import torch', 1)[1]
rep('\ndef plan_rd(', '\n# rd MINI host side (code bit 35)' + mini_src + '\n\ndef plan_rd(')
rep('''                  elif ch[0] in ("rd", "rx"):
                      WK_, CS_ = ch[3], ch[4]''', '''                  elif ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 35) & 1:   # MINI: 128 CTAs x (strip + 2 mini rows)
                      assert not sliced and w.shape[0] % 18 == 0 and ch[3] == 16 and ch[4] == 1, "MINI: N % 18, WK 16, CS 1"
                      if name + "_mini" not in st:
                          pk_ = pack_mini(w, compress_bf16)
                          cm_ = pk_["comp"]
                          pl_ = plan_rd_ve(pk_["G"], pk_["KB"], 16, 1, cm_["rows"].cpu(), cm_["cols"].cpu(), cm_["hb"].cpu(), cm_["lb"].cpu())
                          st[name + "_mini"] = dict(base=pk_["base"], KB=pk_["KB"],
                                                    esc=torch.cat([pl_.flatten(), pk_["perm"]]).contiguous().to(dev),
                                                    u=stream_mini(pk_["units"], pk_["words"], pk_["G"], pk_["KB"], 16).to(dev),
                                                    uvei=stream_mini(pk_["units"], pk_["words"], pk_["G"], pk_["KB"], 16,
                                                                     rec=pl_.contiguous().view(torch.uint8).view(pk_["G"] * 16, 64)).to(dev))
                      st["plans"][key] = st[name + "_mini"]["esc"]
                  elif ch[0] in ("rd", "rx"):
                      WK_, CS_ = ch[3], ch[4]''')
rep('''        if (d9 >> 33) & 1:   # VEI: inline record words (rs = 64 bytes per warp in base bits 8+)''',
    '''        if (d9 >> 35) & 1:   # MINI (128 CTAs x 18 rows; VEI: + inline record words)
            mi_ = st[layer + "_mini"]
            vei_ = (d9 >> 33) & 1
            ext.rd_run(mi_["uvei"] if vei_ else mi_["u"], x, out, mi_["esc"], mi_["KB"], mi_["base"] | ((64 << 8) if vei_ else 0), ch[1], ch[2], ch[3], ch[4], 1, d9)
            return
        if (d9 >> 33) & 1:   # VEI: inline record words (rs = 64 bytes per warp in base bits 8+)''')
open(root + out, 'w').write(s)
print("v92: rd MINI host side")

# ---- sab (scratch/agent_m32c, src/sab.cu): swap-AB register-direct m <= 32 kernel; H200 m32d: unpooler m=32
# ('sab', 4, 2, 8, 2, 1, 2081) 18.50 vs wq 18.94 (in-run). Instantiations: SAB_LIST below (KG = K / (S WK 32)).
s = open(root + out).read()
SAB_LIST = 'X(4, 2, 8, 2, 1, 16, 2081)'
rep('@@RRZ_CU@@\n', '@@RRZ_CU@@\n#define SAB_LIST(X) ' + SAB_LIST + '\n@@SAB_CU@@\n')
rep('int64_t wq_maxclusters(int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS);\n',
    'int64_t wq_maxclusters(int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS);\n'
    'void sab_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t R, int64_t SG, int64_t WK, int64_t RG, int64_t S, int64_t OPT);\n'
    'int64_t sab_smem(int64_t R, int64_t SG, int64_t WK, int64_t RG, int64_t S, int64_t OPT);\n')
rep('"rtws_run", "rrz_run"', '"rtws_run", "rrz_run", "sab_run", "sab_smem"')
SAB_PY = open(root + 'scratch/agent_m32c/sabpack.py').read()
SAB_PY = SAB_PY[SAB_PY.index('def sab_chunks('):]
rep('\ndef compress_r8(w, d9):', '\n' + SAB_PY + '\n\ndef compress_r8(w, d9):')
rep('''    if ch[0] == "cublas":
        torch.mm(x, st[layer][:n].t(), out=out)
        return''', '''    if ch[0] == "cublas":
        torch.mm(x, st[layer][:n].t(), out=out)
        return
    if ch[0] == "sab":    # ("sab", R, SG, WK, RG, S, OPT): swap-AB register-direct (src/sab.cu)
        u_, e_, b_ = st["plans"][(layer, ch)]
        ext.sab_run(u_, x, out, e_, b_, ch[1], ch[2], ch[3], ch[4], ch[5], ch[6])
        return''')
rep('''                  key = (name + ("_s" if sliced else ""), ch)
                  if ch[0] == "og":''', '''                  key = (name + ("_s" if sliced else ""), ch)
                  if ch[0] == "sab":
                      assert not sliced
                      pkk = ("sabpk", name, ch[1], ch[3], ch[4], ch[5], bool(ch[6] & 128), bool(ch[6] & 256), bool(ch[6] & 1024), bool(ch[6] & 2048))
                      if pkk not in st:
                          st[pkk] = sab_pack(w, ch[1], ch[3], ch[4], ch[5], desc=bool(ch[6] & 128), xrot=bool(ch[6] & 256),
                                             uneven=bool(ch[6] & 1024), ein=bool(ch[6] & 2048))
                      pk_ = st[pkk]
                      st["plans"][key] = (pk_["units"], pk_["esc"], pk_["base"])
                      continue
                  if ch[0] == "og":''')
open(root + out, 'w').write(s)
print("v92: + sab (unpooler m=32)")
