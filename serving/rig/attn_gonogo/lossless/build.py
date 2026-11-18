import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tierA_lossless as T
t = time.time(); T.module(); print("built in", round(time.time() - t, 1), "s")
