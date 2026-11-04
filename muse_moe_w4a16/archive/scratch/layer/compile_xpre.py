import importlib.util, sys
spec = importlib.util.spec_from_file_location("lx", "/work/muse_moe_w4a16/scratch/layer/sub_final47_xpre.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sfx = ("-DOKC_PRMTSC=1",)
ext = m._X__ext(tuple(m._X__main_defines(sfx)) + sfx)
ext32 = None
print("W32 compiled:", ext32 is not None and hasattr(ext32, "okc_prep"))
print("MAIN compiled:", [f for f in ("okc_prep", "okc_xpre_img_bytes", "okc_run") if hasattr(ext, f)], "img bytes", ext.okc_xpre_img_bytes())
