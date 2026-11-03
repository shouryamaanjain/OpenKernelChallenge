# TIMING-ONLY HACK (local upper bound, never submit): at T = 1 the qkv GEMV computes only the q / k / v rows (first 1280
# of 2304); the g columns of a persistent qkv buffer keep the values of a full first call on the same inputs.
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:90], s.count(old))
    s = s.replace(old, new)
rep("""        _safe_prep(_uk_prepare_qkv, st, weights["qkv_gate"])""",
    """        _safe_prep(_uk_prepare_qkv, st, weights["qkv_gate"])
        _st2 = {}
        _uk_prepare_qkv(_st2, weights["qkv_gate"][:1280].contiguous())
        st["uk_qh8_units"], st["uk_qh8_esc"], st["uk_qh_KB"], st["uk_qh_base"] = _st2["uk_q8_units"], _st2["uk_q8_esc"], _st2["uk_q_KB"], _st2["uk_q_base"]
        st["ghack_buf"] = torch.zeros(QKV_N, device=weights["qkv_gate"].device, dtype=torch.bfloat16)
        st["ghack_ready"] = [0]""")
rep("""        elif _QRD and T <= 16 and "uk_q8_units" in st:
            _uk_mod().uk_set_carve(_QCARVE)
            _uk_qkv(st, data["attn_input"], qkv_bf)
            _uk_mod().uk_set_carve(-1)""",
    """        elif _GHACK and T == 1 and "uk_qh8_units" in st:
            qkv_bf = st["ghack_buf"].view(1, QKV_N)
            _uk_mod().uk_set_carve(_QCARVE)
            if st["ghack_ready"][0] != data["attn_input"].data_ptr():
                _uk_qkv(st, data["attn_input"], qkv_bf)
                st["ghack_ready"][0] = data["attn_input"].data_ptr()
            else:
                MT, ST, WK, CS, code = _QRD_CFG[8]
                if _QLEAN:
                    code |= 1 << 53
                _uk_mod().rd_run(st["uk_qh8_units"], data["attn_input"], qkv_bf[:, :1280], st["uk_qh8_esc"], st["uk_qh_KB"], st["uk_qh_base"], MT, ST, WK, CS, 1, code)
            _uk_mod().uk_set_carve(-1)
        elif _QRD and T <= 16 and "uk_q8_units" in st:
            _uk_mod().uk_set_carve(_QCARVE)
            _uk_qkv(st, data["attn_input"], qkv_bf)
            _uk_mod().uk_set_carve(-1)""")
rep('_UZK = int(os.environ.get("MUSE_UZK", "0"))', '_GHACK = 0\n_UZK = int(os.environ.get("MUSE_UZK", "0"))')
open(out, "w").write(s)
print(out, len(s.encode()))
