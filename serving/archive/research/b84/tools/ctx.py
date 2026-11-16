import sys
f=sys.argv[1]; after=int(sys.argv[2]) if len(sys.argv)>2 else 2
lines=open(f).read().split("\n")
i=0
while i<len(lines):
    if lines[i].strip().startswith("//"):
        j=i
        while j<len(lines) and lines[j].strip().startswith("//"): j+=1
        if j-i>1:
            print(f"---- L{i+1}-{j} ({sum(len(l)+1 for l in lines[i:j])} B)")
            for k in range(i, min(len(lines), j+after)):
                print(f"{k+1:5d}{'|' if k<j else ' '} {lines[k]}")
        i=j
    else: i+=1
