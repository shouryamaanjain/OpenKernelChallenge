cd /work/muse_moe_w4a16
python3 - <<'PY'
import importlib.util, sys
for f in ("sub_v240f.py", "sub_v240r.py", "sub_v240x.py"):
    spec = importlib.util.spec_from_file_location("m_" + f[:-3], "/work/muse_moe_w4a16/" + f)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    d = tuple(m._X__main_defines(("-DOKC_PRMTSC=1",))) + ("-DOKC_PRMTSC=1",)
    m._X__ext(d)
    print("built", f, flush=True)
PY
for d in $(ls -td /root/.cache/torch_extensions/py312_cu130/okc_moe_w4a16_v216x_*fwarm64_okc_fin* | head -6); do echo "== $(basename $d | cut -c60-)"; cuobjdump -res-usage $d/cuda.cuda.o 2>&1 | grep -E "REG" | head -1; done
