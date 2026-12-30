import csv, statistics, pathlib
from collections import defaultdict
path=pathlib.Path(__file__).resolve().parent
data=defaultdict(list)
log=(path/'runs.log').read_text()
assert 'TESTS_COMPLETE' in log
with (path/'results.csv').open('w') as f:
    out=csv.writer(f)
    out.writerow(['run','M','N','K','v11_us','TFLOP/s','mismatches'])
    for line in log.splitlines():
        if line.startswith('CASE '):
            rep,m,n,k,w,it,rounds=map(int,line.split()[1:])
            assert (m,n,w,it,rounds)==(4096,4096,10,100,5)
        if line.startswith('RESULT '):
            _,duration,errors=line.split()
            us=float(duration)
            assert int(errors)==0 and us>0 and rep==len(data[k])+1
            data[k].append(us)
            out.writerow([rep,m,n,k,us,round(2*m*n*k/us/1e6,4),errors])
assert set(data)=={64,192,256,4096} and all(len(t)==6 for t in data.values())
with (path/'summary.csv').open('w') as f:
    out=csv.writer(f)
    out.writerow(['M','N','K','runs','v11_median_us','min_us','max_us','TFLOP/s'])
    for k,t in sorted(data.items()):
        median=statistics.median(t)
        row=[4096,4096,k,len(t),round(median,6),round(min(t),6),round(max(t),6),round(2*4096*4096*k/median/1e6,2)]
        out.writerow(row)
        print(row)

