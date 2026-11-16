"""Recompute numeric claims in the added Python (no GPU)."""
import math
TOP_K=8; NUM_LOCAL=32; H=4096
MAXT=1024; MAXP=MAXT*TOP_K; MAXR=20480
SCR=max(MAXP,MAXR)
WMAXN=128
pad=16*((SCR+NUM_LOCAL*(WMAXN-1))//WMAXN)-NUM_LOCAL
tile=(SCR+pad)*2*H
rows=2*(SCR+1)
inter=rows*H*2
total=2*inter+2*tile+2*SCR+1024*4+(1+8*4)*4
print("TILE_PAD_ROWS",pad,"tile bytes",tile)
print("scratch bytes",total, total/1e9,"GB", total/2**30,"GiB")
# kernel-side TILE_PAD_ROWS for each build
for name,maxpairs in (("full",MAXT*8),("route_rows",MAXR*1)):
    print(name,"kernel TILE_PAD_ROWS",16*((maxpairs+NUM_LOCAL*(WMAXN-1))//WMAXN)-NUM_LOCAL)
# replica slot
w13=512*32*1152; w2=256*32*1152
print("slot bytes",w13+w2,(w13+w2)/1e6,"MB",(w13+w2)/2**20,"MiB")
# raw NVFP4 expert: w13 [8192,2048] u8 + scales [8192,256]; w2 [4096,2048]+[4096,256]
raw=8192*2048+8192*256+4096*2048+4096*256
print("raw expert bytes",raw,raw/1e6)
print("lcm(1..8)",math.lcm(*range(1,9)))
print("route split min",4*128)
print("16384*8/8",16384*8//8,"20480/16384",20480/16384)
print("warm-up shard", 16384//8, "rows x 8192")
print("CA 16MB rows of 4096:",16*2**20//(4096*2), " rows of 8192:",16*2**20//(8192*2))
print("verify qkv width (16Hkv+2Hkv)*64 with gate:", (8+1+1+8))
