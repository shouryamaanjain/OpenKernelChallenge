import csv, glob, io, os
here = os.path.dirname(os.path.abspath(__file__))
keys = ['gpu__time_duration.sum', 'dram__bytes_read.sum', 'dram__bytes_write.sum', 'dram__throughput.avg.pct_of_peak_sustained_elapsed',
        'lts__t_sectors_srcunit_tex_op_read.sum', 'l1tex__t_sector_hit_rate.pct', 'sm__warps_active.avg.pct_of_peak_sustained_active',
        'smsp__inst_executed.sum', 'launch__registers_per_thread', 'launch__grid_size', 'launch__block_size', 'launch__occupancy_limit_registers']
for f in sorted(glob.glob(here + '/ncu/*.csv')):
    lines = [l for l in open(f) if l.startswith('"')]
    if len(lines) < 3:
        print(os.path.basename(f), 'no data'); continue
    rows = list(csv.reader(io.StringIO(''.join(lines))))
    hdr, unit, val = rows[0], rows[1], rows[2]
    d = dict(zip(hdr, val)); u = dict(zip(hdr, unit))
    print(os.path.basename(f)[:-4], '|', d.get('Kernel Name', '')[:40], '|', ' | '.join(f"{k.split('.')[0].replace('__', ':')}={d.get(k, '?')}{u.get(k, '')}" for k in keys))
