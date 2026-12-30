from pathlib import Path
import csv,statistics
root=Path(__file__).resolve().parent
history=root.parent/'sh02-dev_20261224_1640_v15'
ref={(int(r['K']),int(r['smem'])):r for r in csv.DictReader((history/'comparison.csv').open())}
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
    _,case,rep,m,n,k,w,it,r=line.split()
    assert case in ('4','6','4t4','6t4')
    p,tm=int(case[0]),4 if case.endswith('t4') else 2
    assert (m,n,w,it,r)==('4096','4096','10','100','5')
    assert 'B300' in lines[i+1] and 'CUTLASS 4.8.0' in lines[i+1]
    j=i+2
    if lines[j].startswith('D['): j+=1
    tag,t,err=lines[j].split()
    assert tag=='RESULT'
    runs.append(dict(rep=int(rep),smem=p,tmem=tm,M=m,N=n,K=int(k),us=float(t),mismatches=int(err)))
assert len(runs)==96
write('results.csv',runs)
assert not any(r['mismatches'] for r in runs)
summary=[]
for k in (64,192,256,4096):
    for p in (4,6):
        for tm in (2,4):
            sample=[r for r in runs if (r['K'],r['smem'],r['tmem'])==(k,p,tm)]
            assert [r['rep'] for r in sample]==list(range(1,7))
            a=[r['us'] for r in sample]
            t=statistics.median(a)
            if tm==2: t2=t
            b=float(ref[k,p]['v15_us'])
            cut=float(ref[k,p]['historical_cutlass_us'])
            summary.append(dict(K=k,smem=p,tmem=tm,v16_us=t,min_us=min(a),max_us=max(a),
                v16_t2_us=t2,throughput_vs_t2_pct=(t2/t-1)*100,
                v15_historical_t2_us=b,throughput_vs_v15_t2_pct=(b/t-1)*100,
                v16_tflops=2*4096**2*k/t/1e6,historical_cutlass_us=cut,pct_cutlass=100*cut/t))
            print(f"K={k:4} P{p}T{tm}  {t:8.4f} us [{min(a):.4f}, {max(a):.4f}]  vs T2 {(t2/t-1)*100:+.3f}%   vs v15 {(b/t-1)*100:+.3f}%   {100*cut/t:.2f}% CUTLASS")
write('comparison.csv',summary)
