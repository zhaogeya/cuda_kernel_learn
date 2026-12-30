from pathlib import Path
import csv,statistics
root=Path(__file__).resolve().parent
history=root.parent/'sh02-dev_20261223_1947_v13'
ref={(int(r['K']),int(r['smem'])):r for r in csv.DictReader((history/'summary.csv').open())}
def write(name,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
lines=(root/'runs.log').read_text().splitlines()
assert lines[-1]=='TESTS_COMPLETE'
runs=[]
for i,line in enumerate(lines):
    if not line.startswith('CASE '):continue
    _,p,rep,m,n,k,w,it,r=line.split()
    assert (m,n,w,it,r)==('4096','4096','10','100','5')
    assert 'B300' in lines[i+1] and 'CUTLASS 4.8.0' in lines[i+1]
    tag,t,err=lines[i+2].split()
    assert tag=='RESULT' and err=='0'
    runs.append(dict(rep=int(rep),smem=int(p),tmem=2,M=m,N=n,K=int(k),us=float(t),mismatches=int(err)))
assert len(runs)==48
write('results.csv',runs)
summary=[]
for k in (64,192,256,4096):
    for p in (4,6):
        sample=[r for r in runs if r['K']==k and r['smem']==p]
        assert [r['rep'] for r in sample]==list(range(1,7))
        a=[r['us'] for r in sample]
        t=statistics.median(a)
        b=float(ref[k,p]['median_us'])
        cut=float(ref[k,p]['historical_cutlass_us'])
        summary.append(dict(K=k,smem=p,tmem=2,v14_us=t,min_us=min(a),max_us=max(a),v13_historical_us=b,latency_change_pct=(t/b-1)*100,throughput_change_pct=(b/t-1)*100,v14_tflops=2*4096**2*k/t/1e6,historical_cutlass_us=cut,pct_cutlass=100*cut/t))
write('comparison.csv',summary)
print((root/'comparison.csv').read_text())
