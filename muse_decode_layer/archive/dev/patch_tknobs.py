"""T-specific knob overrides for the Nov 5 00:00 H200 sweep (probe-only unless a variant wins):
  _QCARVE16 (env MUSE_QCARVE16, default 0 = _QCARVE): qkv (rd) carveout and the matching FXS attention carveout at 8 < T <= 16
  _PREW32   (env MUSE_PREW32, default 0 = _PREW): pooler pre-wait units at T > 16 (T <= 32 GEMV path)
usage: python3 dev/patch_tknobs.py IN OUT"""
import sys

src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rep('_QCARVE8 = int(os.environ.get("MUSE_QCARVE8", "70"))',
    '_QCARVE8 = int(os.environ.get("MUSE_QCARVE8", "70"))\n'
    '_QCARVE16 = int(os.environ.get("MUSE_QCARVE16", "0"))\n'
    '_PREW32 = int(os.environ.get("MUSE_PREW32", "0"))\n\n'
    'def _qc(T):\n'
    '    return _QCARVE8 if (_QCARVE8 and T == 8) else (_QCARVE16 if (_QCARVE16 and 8 < T <= 16) else _QCARVE)')
rep("_uk_mod().uk_set_carve(_QCARVE8 if (_QCARVE8 and T == 8) else _QCARVE)", "_uk_mod().uk_set_carve(_qc(T))")
rep("(((1 << 48) | (_QCARVE << 49)) if _A_FXS >= 3 else 0)", "(((1 << 48) | (_qc(T) << 49)) if _A_FXS >= 3 else 0)")
rep("(_PREW_E if (_BND4_ET and T <= _BND4_ETT) else _PREW) | (_pc_field(T) << 8)",
    "(_PREW_E if (_BND4_ET and T <= _BND4_ETT) else (_PREW32 if (_PREW32 and T > 16) else _PREW)) | (_pc_field(T) << 8)")
compile(s, out, "exec")
open(out, "w").write(s)
print("wrote", out, len(s.encode()))
