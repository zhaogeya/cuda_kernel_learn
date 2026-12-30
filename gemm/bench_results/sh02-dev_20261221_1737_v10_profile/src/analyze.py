"""Regenerate CSV summaries from the local capture. Python 3.9+, standard library."""
from pathlib import Path
import csv, hashlib, statistics, os, math
os.chdir(Path(__file__).resolve().parent.parent)
def save(name, rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def med(x):return statistics.median(x)
def p90(x):return sorted(x)[math.ceil(.9*len(x))-1]
metrics="""gpu__time_duration.sum
sm__cycles_elapsed.avg
sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed
sm__throughput.avg.pct_of_peak_sustained_elapsed
gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed
lts__throughput.avg.pct_of_peak_sustained_elapsed
lts__t_sector_hit_rate.pct
dram__bytes_read.sum
dram__bytes_write.sum
smsp__inst_executed.sum
smsp__warps_eligible.avg.per_cycle_active
smsp__issue_active.avg.pct_of_peak_sustained_active
sm__warps_active.avg.pct_of_peak_sustained_active
smsp__sass_inst_executed_op_shared_st.sum
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum
l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum
launch__block_size
launch__grid_size
launch__registers_per_thread
launch__shared_mem_per_block""".split()
ncu=[]
sha={p:s for s,p in (l.split() for l in Path('reports.sha256').read_text().splitlines())}
for k in (4096,64):
    for cache in ('none','all'):
        for impl in ('v10','cutlass'):
            stem=f'{impl}_k{k}_{cache}'
            path=f'reports/{stem}.ncu-rep'
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha[path]
            with open(f'metrics/{stem}.raw.csv') as f:
                h,u,v=list(csv.reader(f))
            d=dict(zip(h,v))
            assert ('gemm_v10' if impl=='v10' else 'device_kernel') in d['Kernel Name']
            assert u[h.index(metrics[0])]=='ns'
            ncu.append(dict(k=k,cache=cache,implementation=impl,report=path,**{m:d[m] for m in metrics}))
save('ncu_summary',ncu)
warps=[]
runs=[]
validations=0
for log in ('ncu','clock'):
    text=Path(log+'_run.log').read_text()
    assert log.upper()+'_DONE' in text
    for line in text.splitlines():
        if line.startswith('RUN '):
            args=line.split()
            k=int(args[-4])
            mode=('clock' if log=='clock' else 'baseline') if args[1]!='ncu' else 'ncu'
        elif line.startswith('SAMPLE '):rep=int(line.split()[1])
        elif line.startswith('FIELDS '):fields=line.split()[1].split(',')
        elif line.startswith('CLOCK '):
            rec=dict(zip(fields,map(int,line.split()[1].split(','))))
            assert rec['k']==k and rec['tasks']==(1024+147-rec['cta'])//148
            assert rec['tiles']==rec['tasks']*k//64 and rec['role']>0
            warps.append(dict(run=rep,**rec))
        elif line.startswith('RESULT '):
            _,a,b,m=line.split()
            assert int(m)==0
            validations+=1
            if mode=='ncu':continue
            run=1+sum(r['mode']==mode and r['k']==k for r in runs)
            runs.append(dict(k=k,mode=mode,run=run,v10_us=float(a),cutlass_us=float(b),mismatches=int(m)))
assert len(warps)==len({(r['k'],r['run'],r['cta'],r['warp']) for r in warps})==8880
save('clock_warps',warps)
save('bench_runs',runs)
results=[]
stats=[]
for k in (4096,64):
    def times(mode,key):
        x=[r[key] for r in runs if r['mode']==mode and r['k']==k]
        assert len(x)==(3 if mode=='baseline' else 5)
        return med(x)
    a,b,c=times('baseline','v10_us'),times('baseline','cutlass_us'),times('clock','v10_us')
    flop=2*4096*4096*k/1e6
    results.append(dict(k=k,v10_us=a,cutlass_us=b,v10_TFLOPs=flop/a,cutlass_TFLOPs=flop/b,pct_cutlass=100*b/a,clock_us=c,clock_delta_pct=100*(c/a-1)))
    for w in (4,5,0,1,2,3):
        data=[r for r in warps if r['k']==k and r['warp']==w]
        assert len(data)==740
        role=['epilogue']*4+['TMA','MMA']
        for f in fields[5:]:
            if not any(r[f] for r in data):continue
            def count(r):
                if f in ['setup','alloc','role','dealloc','tail']:return 1
                if f in ['wait_empty','issue_tma']:return r['tiles']-1
                if f in ['wait_full','issue_mma']:return r['tiles']
                return r['tasks']
            samples=[r[f]/count(r) for r in data]
            pct=None if f in ['setup','alloc','dealloc','tail'] else round(sum(r[f] for r in data)*100/sum(r['role'] for r in data),3)
            stats.append(dict(k=k,warp=w,producer_or_consumer=role[w],field=f,samples=len(samples),
                events=sum(map(count,data)),cycles_per_event=round(sum(r[f] for r in data)/sum(map(count,data)),3),
                p50_cta_cycles_per_event=round(med(samples),3),p90_cta_cycles_per_event=round(p90(samples),3),
                pct_of_warp_role=pct,scope=('deferred_barrier_exclude' if f in ['tail','store_sync'] else ('per_CTA' if count(data[0])==1 else 'per_event'))))
save('bench_summary',results)
save('clock_summary',stats)
assert validations==24
print('Verified 8 profiles, 24 validations,',len(warps),'warp samples')

