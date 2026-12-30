from pathlib import Path
from statistics import median
from collections import Counter
import csv,re,subprocess,sys
root=Path(__file__).resolve().parent
log=(root/'paired.log').read_text()
assert 'TESTS_COMPLETE' in log
keys=('control','v12')
data={}
with (root/'paired.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['implementation','run','M','N','K','us','TFLOP/s','mismatches'])
    for line in log.splitlines():
        if line.startswith('CASE '):
            label=line.split()[1]
            rep,m,n,k,warm,iters,rounds=map(int,line.split()[2:])
            assert (m,n,warm,iters,rounds)==(4096,4096,10,100,5)
        if line.startswith('RESULT '):
            _,us,err=line.split()
            us=float(us)
            assert int(err)==0 and us>0 and (label,k,rep) not in data
            data[label,k,rep]=us
            w.writerow([label,rep,m,n,k,us,2*m*n*k/us/1e6,err])
assert len(data)==48
with (root/'comparison.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['K','lane0_us','elect_us','elect_min_us','elect_max_us','saved_us','throughput_change_pct','elect_TFLOPS','faster_pairs','pairs'])
    for k in [64,192,256,4096]:
        x,y=([data[t,k,r] for r in range(1,7)] for t in keys)
        a,b=map(median,[x,y])
        row=[k,a,b,min(y),max(y),a-b,100*(a/b-1),2*4096*4096*k/b/1e6,sum(i>j for i,j in zip(x,y)),6]
        w.writerow(row)
        print([round(n,5) for n in row])
s=[]
for l in log.splitlines():
    if l.startswith('CASE '): key=l.split()[1]
    if l.startswith(('CASE ','RESULT ','GPU ')) and key=='control': continue
    s.append(l.replace('CASE v12 ','CASE '))
(root/'runs.log').write_text('\n'.join(s)+'\n')
subprocess.run([sys.executable,str(root/'summarize.py')],check=True)
for t in keys:
    asm=(root/(t+'.sass')).read_text()
    inst=[l.split(';')[0].strip() for l in asm.splitlines() if re.match(r'^\s*/\*[a-f\d]{4,}\*/',l)]
    idx=[i for i,line in enumerate(inst) if 'UTCHMMA' in line]
    intervals=[inst[i+1:j] for n,(i,j) in enumerate(zip(idx,idx[1:])) if n%4!=3]
    print(t,len(idx),'MMA, op count / broadcast / R2UR / ELECT:',Counter((len(g),sum('R2UR.BROADCAST' in z for z in g),sum('R2UR ' in z for z in g),sum('ELECT ' in z for z in g)) for g in intervals))
    print('kernel-wide static',[(o,asm.count(o)) for o in ['R2UR.BROADCAST','R2UR ','ELECT ','UIADD3','BSYNC.RECONVERGENT']])
for p in sorted(root.glob('k*cta*.csv')):
    rows=list(csv.DictReader(p.open()))
    for r in rows:
        task=int(r['task'])//148
        if int(r['k_tile'])>=0:
            slot=task*(int(r['k'])//64)+int(r['k_tile'])
            assert int(r['smem_stage'])==slot%4
            if r['phase']!='-1':
                assert int(r['phase'])==((slot//4)%2)^(r['warp']=='4')
        if int(r['tmem_stage'])>=0:
            assert int(r['tmem_stage'])==task%2
            if r['event'] in ['wait_tmem_empty','wait_tmem_full']:
                assert int(r['phase'])==((task//2)%2)^(r['warp']=='5')
    print(p.name,len(rows),'events SM',rows[0]['sm'])
    html=p.with_suffix('.html').read_text()
    assert '__EVENTS__' not in html and '__ORIGIN__' not in html
    subprocess.run(['node','--check'],input=html.split('<script>')[1].split('</script>')[0],text=True,check=True)
