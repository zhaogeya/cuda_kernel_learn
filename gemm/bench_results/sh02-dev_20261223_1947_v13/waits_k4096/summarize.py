import csv,statistics as st
from pathlib import Path
from collections import defaultdict
groups=defaultdict(list)
for run in range(1,6):
    with open(f'waits_{run}.csv') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==148*6
    for i,r in enumerate(rows):
        c,w=divmod(i,6)
        d={k:int(v) for k,v in r.items()}
        assert d['cta']==c and d['warp']==w
        assert 0 < sum(list(d.values())[3:])<=d['span']
        groups[w].append(d)
out=[]
for w,rr in groups.items():
    span=sum(r['span'] for r in rr)
    ranks=[]
    for key in list(rr[0])[3:]:
        t=sum(r[key] for r in rr)
        if not t: continue
        ratios=[100*sum(r[key] for r in rr[j:j+148])/sum(r['span'] for r in rr[j:j+148]) for j in range(0,len(rr),148)]
        ranks.append(dict(warp=w,event=key,mean_cycles=t/len(rr),mean_span=span/len(rr),pct=100*t/span,min_run_pct=min(ratios),max_run_pct=max(ratios)))
    ranks.sort(key=lambda x:-x['pct'])
    print(w,round(span/len(rr)),[(x['event'],round(x['mean_cycles']),round(x['pct'],2)) for x in ranks])
    out.extend(ranks)
with open('summary.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
