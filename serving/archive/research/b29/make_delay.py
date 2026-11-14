"""Batch 29: the test-only packing delay against the wt-b snapshot in base/ (nvfp4_experts.cuh).
Writes d2_test_delay.diff and variant/ (the four headers, nvfp4_experts.cuh edited) for CPU compiles.
Run: python3 -I make_delay.py"""
import difflib
import pathlib
import shutil

HERE = pathlib.Path(__file__).resolve().parent
K = "python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts.cuh"
SRC = (HERE / "base" / "nvfp4_experts.cuh").read_text()

OLD = """        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XBLK + k / per_block)
                     : "memory");
    }
  }
}
"""
NEW = """        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XBLK + k / per_block)
                     : "memory");
    }
#ifdef TEST_PACK_ROUND_DELAY_NS
    // Rig test only, never in a patch: hold the next round back so W13 units start before late blocks are packed.
    for (const unsigned long long t0 = gtime(); gtime() - t0 < (unsigned long long)(TEST_PACK_ROUND_DELAY_NS);)
      __nanosleep(256);
#endif
  }
}
"""
assert SRC.count(OLD) == 1
out = SRC.replace(OLD, NEW)
var = HERE / "variant"
var.mkdir(exist_ok=True)
for f in (HERE / "base").glob("nvfp4_experts*.cuh"):
    shutil.copy(f, var / f.name)
(var / "nvfp4_experts.cuh").write_text(out)
diff = difflib.unified_diff(SRC.splitlines(True), out.splitlines(True), f"a/{K}", f"b/{K}", n=3)
(HERE / "d2_test_delay.diff").write_text("".join(diff))
print("wrote d2_test_delay.diff and variant/")
