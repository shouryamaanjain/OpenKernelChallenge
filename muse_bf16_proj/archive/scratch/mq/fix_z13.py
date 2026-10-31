# fix_z13.py: make the 13-bit router formats (rqz1 / rqzc / rqzs / rrz) robust to the judge's weights.
# The packers raised "exponent range wider than the window" when a single hi / lo value fell below the 16-entry
# (15 with a zero code) exponent window, so on the H200 every 13-bit candidate was skipped. Instead, values below the
# window are clamped to the smallest in-window magnitude (same sign, low byte 0): that changes hi + lo by less than
# 2^(2 base - 126) in absolute terms (~2^-34 for these weights), far below the hi + lo split's own rounding.
# usage: python scratch/mq/fix_z13.py <in.py> <out.py>
import sys

OLD_Z13 = '''    En = E[nzm]
    base = int(En.max()) - 15
    if int(En.min()) < base + (1 if zero_code else 0):
        raise ValueError("z13: exponent range wider than the window")
    L = (u & 0xFF).to(torch.uint8)'''
NEW_Z13 = '''    En = E[nzm]
    base = int(En.max()) - 15
    lowE = base + (1 if zero_code else 0)
    clamp = nzm & (E < lowE)
    if bool(clamp.any()):   # rare values below the window -> smallest in-window magnitude (same sign, low byte 0)
        if int(clamp.sum()) > 64:
            raise ValueError("z13: exponent range wider than the window")
        u = torch.where(clamp, (u & 0x8000) | (lowE << 8), u)
        E = (u >> 8) & 0x7F
    L = (u & 0xFF).to(torch.uint8)'''

OLD_RQ = '''    En = E[nz]
    base = int(En.max()) - 15
    if int(En.min()) < base + (1 if zero_code else 0):
        raise ValueError("13-bit: exponent range wider than the window")
    return u & 0xFF, torch.where(nz, E - base, torch.zeros_like(E)), (u >> 15) & 1, base'''
NEW_RQ = '''    En = E[nz]
    base = int(En.max()) - 15
    lowE = base + (1 if zero_code else 0)
    clamp = nz & (E < lowE)
    if bool(clamp.any()):   # rare values below the window -> smallest in-window magnitude (same sign, low byte 0)
        if int(clamp.sum()) > 64:
            raise ValueError("13-bit: exponent range wider than the window")
        u = torch.where(clamp, (u & 0x8000) | (lowE << 8), u)
        E = (u >> 8) & 0x7F
    return u & 0xFF, torch.where(nz, E - base, torch.zeros_like(E)), (u >> 15) & 1, base'''


def main():
    s = open(sys.argv[1]).read()
    assert s.count(OLD_Z13) == 1, "z13 planes"
    assert s.count(OLD_RQ) == 1, "rq fields"
    s = s.replace(OLD_Z13, NEW_Z13).replace(OLD_RQ, NEW_RQ)
    open(sys.argv[2], "w").write(s)
    print("wrote", sys.argv[2])


if __name__ == "__main__":
    main()
