# cross-bucket candidates: MT = 1 rd routes serve both the m = 1 and m = 8 buckets, but some H200 winners of one bucket
# were never offered in the other (scratch/route_judge.py evidence, Oct 31)
ADD = {
    ("pooler", 1): [("rd", 1, 1, 16, 1, 2277), ("rd", 1, 1, 16, 1, 8390885)],    # m=8 winners (x8 / x1)
    ("pooler", 8): [("rd", 1, 1, 16, 1, 8389349)],                               # m=1 winner (x11)
    ("qkv_gate", 8): [("rd", 1, 1, 16, 1, 137447342197)],                        # m=1 winner (x12)
    ("o", 1): [("rd", 1, 2, 8, 1, 12585189)],                                    # m=8 runner-up
    ("unpooler", 1): [("rd", 1, 2, 8, 4, 25778192485), ("rd", 1, 2, 8, 4, 8388709)],   # m=8 winners (x13 / x3)
}
