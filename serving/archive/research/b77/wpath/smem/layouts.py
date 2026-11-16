"""Shared-memory layouts of the route_rows build (snap-X13 nvfp4_experts.cuh L351-358) for candidate W geometries.
Sizes: sizeof(Sched) 22,464 (route_rows) / 47,264 (full), measured by dump_layout.cu; Desc 32 B; NCW 8."""
LIMIT = 232448
def layout(nslot, slot, part, npart=4, sched=22464):
    ring = nslot * slot
    bars = (4 * nslot + 2 * npart) * 8
    desc_off = ring + part + bars
    sched_off = (desc_off + 32 * nslot + 15) // 16 * 16
    total = sched_off + sched
    return dict(ring=ring, part_off=ring, part=part, bar_off=ring + part, bars=bars, desc_off=desc_off,
                sched_off=sched_off, total=total, spare=LIMIT - total)
S_TODAY, S_C = 9216 + 128 * 256, 18432 + 128 * 256
rows = [
    ("today (X13)", layout(4, S_TODAY, 16384)),
    ("C: 4 slots, PART 16K (W13 tile in 2 halves)", layout(4, S_C, 16384)),
    ("C: 4 slots, PART 32K", layout(4, S_C, 32768)),
    ("C: 4 slots, PART 16K, postw out of Sched", layout(4, S_C, 16384, sched=22464 - 16384)),
    ("C: 3 slots, PART 16K + 16K ext (NPART 4)", layout(3, S_C, 32768)),
    ("C: 3 slots, NPART 8", layout(3, S_C, 32768, npart=8)),
    ("C: 3 slots, PART 16K (W13 tile in 2 halves)", layout(3, S_C, 16384)),
    ("full build, C: 3 slots, PART 32K", layout(3, S_C, 32768, sched=47264)),
    ("full build, C: 3 slots, NPART 8", layout(3, S_C, 32768, npart=8, sched=47264)),
]
for name, l in rows:
    print(f"{name:48s} ring {l['ring']:7,d} part@{l['part_off']:7,d}+{l['part']:6,d} bars@{l['bar_off']:7,d}+{l['bars']:3d} "
          f"desc@{l['desc_off']:7,d} sched@{l['sched_off']:7,d} total {l['total']:7,d} spare {l['spare']:7,d}")
