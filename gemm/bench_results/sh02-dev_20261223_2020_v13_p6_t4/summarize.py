from pathlib import Path
import csv,statistics
root=Path(__file__).resolve().parent
old=root.parent/'sh02-dev_20261223_1947_v13'
ref={int(r['K']):r for r in csv.DictReader((old/'summary.csv').open()) if r['smem']=='6' and r['tmem']=='2'}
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
    _,name,rep,m,n,k,w,it,r=line.split()
    assert (name,m,n,w,it,r)==('P6T4','4096','4096','10','100','5')
    assert 'B300' in lines[i+1] and 'CUTLASS 4.8.0' in lines[i+1]
    tag,t,err=lines[i+2].split()
    assert tag=='RESULT' and err=='0'
    runs.append(dict(rep=int(rep),smem=6,tmem=4,M=m,N=n,K=int(k),us=float(t),mismatches=int(err)))
assert len(runs)==24
write('results.csv',runs)
summary=[]
for k in (64,192,256,4096):
    a=[r['us'] for r in runs if r['K']==k]
    assert [r['rep'] for r in runs if r['K']==k]==list(range(1,7))
    t=statistics.median(a)
    b=float(ref[k]['median_us'])
    cut=float(ref[k]['historical_cutlass_us'])
    summary.append(dict(K=k,t2_historical_us=b,t2_min_us=ref[k]['min_us'],t2_max_us=ref[k]['max_us'],t4_us=t,t4_min_us=min(a),t4_max_us=max(a),latency_change_pct=(t/b-1)*100,throughput_change_pct=(b/t-1)*100,t4_tflops=2*4096**2*k/t/1e6,historical_cutlass_us=cut,pct_cutlass=100*cut/t))
write('comparison.csv',summary)
print((root/'comparison.csv').read_text())
