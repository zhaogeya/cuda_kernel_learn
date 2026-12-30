from pathlib import Path
import csv,statistics as st
root=Path(__file__).resolve().parent
def read(f):
    return list(csv.DictReader((root/f).open(encoding='utf-8-sig')))
def write(f,rows):
    with (root/f).open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
v12={int(r['K']):float(r['elect_us']) for r in read('../sh02-dev_20261222_1550_v12_elect/comparison.csv')}
hist=read('../yc-dev-33_20261222_1205_v12/overview_v1_v12.csv')
kvals=[64,192,256,4096]
cut={k:float(hist[-1][f'K{k}_cutlass_us']) for k in kvals}
lines=(root/'runs.log').read_text().splitlines()
assert lines[-1]=='TESTS_COMPLETE'
runs=[]
for i,line in enumerate(lines):
    if not line.startswith('CASE '):continue
    _,p,r,m,n,k,w,it,rounds=line.split()
    assert (m,n,w,it,rounds)==('4096','4096','10','100','5')
    assert 'B300' in lines[i+1] and 'CUTLASS 4.8.0' in lines[i+1]
    res,t,err=lines[i+2].split()
    assert res=='RESULT' and err=='0'
    runs.append(dict(rep=int(r),smem=int(p),tmem=2,M=m,N=n,K=int(k),us=float(t),mismatches=int(err)))
assert len(runs)==72
write('results.csv',runs)
stats=[]
def times(p,k):
    return [r['us'] for r in runs if r['smem']==p and r['K']==k]
for k in kvals:
    for p in (4,5,6):
        a=times(p,k)
        assert len(a)==6
        t=st.median(a)
        stats.append(dict(K=k,smem=p,tmem=2,median_us=t,min_us=min(a),max_us=max(a),TFLOPS=2*4096**2*k/t/1e6,v12_us=v12[k],latency_drop_vs_v12_pct=100*(1-t/v12[k]),throughput_vs_v12_change_pct=100*(v12[k]/t-1),historical_cutlass_us=cut[k],pct_cutlass=100*cut[k]/t,win_vs_p4=sum(x<y for x,y in zip(a,times(4,k)))))
        print(k,p,round(t,4),round(min(a),4),round(max(a),4),round(stats[-1]['latency_drop_vs_v12_pct'],2),round(stats[-1]['pct_cutlass'],2),stats[-1]['win_vs_p4'])
write('summary.csv',stats)
comparison=[]
for k in kvals:
    subset=[v for v in stats if v['K']==k]
    best=min(subset,key=lambda v:v['median_us'])
    comparison.append(dict(K=k,**{f'v{idx}_historical_us':next(r for r in hist if r['version'].startswith(f'v{idx} '))[f'K{k}_median_us'] for idx in (9,10,11)},v12_elect_historical_us=v12[k],**{f'v13_p{r["smem"]}_us':r['median_us'] for r in subset},cutlass_historical_us=cut[k],best_v13_smem=best['smem'],best_pct_cutlass=best['pct_cutlass']))
write('comparison.csv',comparison)
