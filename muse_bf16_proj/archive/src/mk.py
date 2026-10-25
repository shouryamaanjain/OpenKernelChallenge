import sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
tmpl, outp = sys.argv[1], sys.argv[2]
s = open(root + tmpl).read()
import re
for name in re.findall(r'@@([A-Z0-9_]+)_CU@@', s):
    s = s.replace(f'@@{name}_CU@@', open(root + f'src/{name.lower()}.cu').read())
open(root + outp, 'w').write(s)
print('wrote', outp, len(s))
