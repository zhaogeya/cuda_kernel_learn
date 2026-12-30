from collections import Counter
from pathlib import Path
import csv,re
root=Path(__file__).resolve().parent
out=[]
for f in [root/'../sh02-dev_20261222_1550_v12_elect/v12.sass',*(root/f'p{p}.sass' for p in [4,5,6])]:
    ops={}
    loops=[]
    for line in f.read_text().splitlines():
        m=re.search(r'/\*([a-f0-9]{4,})\*/\s+(?:@!?\w+\s+)?([A-Z0-9_.]+)\s+(.*)',line)
        if not m: continue
        addr=int(m[1],16)
        ops[addr]=m[2]
        if m[2]=='BRA' and m[3].startswith('0x'):
            start=int(m[3].split()[0].rstrip(";"),16)
            sub=Counter(op for pc,op in ops.items() if start<=pc<=addr)
            if sub['UTCHMMA']==16 and addr>start: loops.append((start,addr,sub))
    print(f.name,[(hex(a),hex(b),sum(c.values()),c.most_common(6)) for a,b,c in loops])
    if loops:
        a,b,c=min(loops,key=lambda t:t[1]-t[0])
        out.append(dict(file=f.name,start=hex(a),end=hex(b),inst=sum(c.values()),**{k:c[k] for k in ['UTCHMMA','UTCBAR','UMOV','R2UR','R2UR.BROADCAST','ULOP3.LUT']}))
if out:
    with (root/'sass_counts.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
