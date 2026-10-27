# lossless round trip of pack_z1 (emulated z1k decode) for the judge weights and a few other seeds
from common2 import *
with gpu_lock():
    for seed in (None, 1, 2, 3):
        W, w, hi, lo = weights(seed)
        uh = hi.view(torch.int16).int() & 0xFFFF
        ul = lo.view(torch.int16).int() & 0xFFFF
        nzlo = int((lo.float() == 0).sum())
        for NW in (16, 8):
            for hzc in (False, True):
                blk, bh, bl = pack_z1(hi, lo, NW, hzc)
                dh, dl = unpack_z1(blk, NW, bh, bl, hzc)
                ok = torch.equal(dh, uh) and torch.equal(dl, ul)
                print(f'seed {seed} NW={NW} hzc={hzc}: bytes {blk.numel()} bases {bh} {bl} lo zeros {nzlo} lossless {ok}', flush=True)
                assert ok
