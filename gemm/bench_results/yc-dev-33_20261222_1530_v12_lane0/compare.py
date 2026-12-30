from pathlib import Path
from statistics import median
import csv
import re
import subprocess
root = Path(__file__).resolve().parent
versions = [root.parent / 'yc-dev-33_20261222_1205_v12', root.parent / 'yc-dev-33_20261222_1525_v12_no_warp_sync', root]
def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def times(p,k):
    r = [x for x in read(p/'results.csv') if int(x['K'])==k]
    assert len(r)==6 and all(x['mismatches']=='0' and x['M']==x['N']=='4096' for x in r)
    return [float(x['v12_us']) for x in r]
base=read(versions[0]/'overview_v1_v12.csv')[-1]
with (root/'comparison.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['K','with_sync_us','no_sync_us','lane0_us','lane0_min_us','lane0_max_us','change_vs_no_sync_us','throughput_vs_no_sync_pct','throughput_vs_original_pct','lane0_TFLOPS','historical_cutlass_us','pct_historical_cutlass'])
    for k in [64,192,256,4096]:
        a,b,c=[times(p,k) for p in versions]
        x,y,z=map(median,[a,b,c])
        ref=float(base[f'K{k}_cutlass_us'])
        values=[k,x,y,z,min(c),max(c),z-y,(y/z-1)*100,(x/z-1)*100,2*4096**2*k/z/1e6,ref,ref/z*100]
        w.writerow(values)
        print([round(n,5) for n in values])
for p in versions:
    s=(p/'v12.sass').read_text()
    mma=s.split('UTCHMMA')
    print(p.name, [(name, s.count(name)) for name in ['WARPSYNC.COLLECTIVE','BSYNC.RECONVERGENT','UTCHMMA']])
    print('first MMA pair: intervening ops / R2UR', len(re.findall(r'/\*[0-9a-f]{4,}\*/',mma[1]))-1, mma[1].count('R2UR.BROADCAST'))
for p in sorted(root.glob('k*cta*.csv')):
    rows=read(p)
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
