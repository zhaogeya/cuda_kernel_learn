from pathlib import Path
import hashlib,re
base=Path('../v13_p6.cu').read_text()
assert hashlib.sha256(base.encode()).hexdigest()=='aa02f35d7d9323fbaa832ee60a2084bc9ccfa6a6de61c65e22782bb9c4f35ef2'
src=Path('../../sh02-dev_20261222_1550_v12_elect/trace_v12')
driver=Path('../bench_v13.cu').read_text().replace('if (argc != 7)', 'if (argc != 8)').replace('    return mismatches ? 2 : 0;', '    if (!mismatches) dump_stats(argv[7]);\n    return mismatches ? 2 : 0;')
Path('driver.cu').write_text('void dump_stats(const char*);\n'+driver)
# Update the previous timeline probe insertion points for the v13 P6 snapshot.
s=(src/'trace.py').read_text()
s=s[s.index('def kernel('):s.index('def driver(')]
idx={212:209,231:228,242:239,244:241,248:248,250:250,253:244,255:253,268:266,273:271,286:290,290:293,305:307,307:309,311:313,312:314,388:390,389:391,390:392}
idx.update({j:j+2 for j in range(327,383)})
s=re.sub(r'\b(\d{3})\b',lambda m:str(idx.get(int(m[0]),int(m[0]))),s)
s=s.replace('v12','v13')
exec(s)
events=(src/'events.cuh').read_text().replace('V12','V13').replace('v12','v13')
Path('events.cuh').write_text(events)
Path('timeline.cu').write_text('''#define V13_TRACE_CTA 0
#define V13_TRACE_CAPACITY 1400
#include "events.cuh"
'''+kernel(base)+'''
void dump_stats(const char* file){v13trace::dump(file,1,4096,4096,4096);}
''')
t=(src/'timeline.html.in').read_text().replace('v12（elect.sync）','v13 · SMEM 6 / TMEM 2')
Path('timeline.html.in').write_text(t)
s=(src/'trace.py').read_text()
Path('render.py').write_text(s[:s.index('HERE =')]+'''HERE=Path(__file__).resolve().parent
CTAS=148
'''+s[s.index('def read_events('):s.index('def capture(')]+"""render(HERE/'k4096_cta0_run1.csv')
""")
stages=[(241,241,'init_sync'),(253,253,'ready_sync'),(266,266,'wait_empty'),(290,290,'wait_tmem_empty'),(293,293,'wait_full'),(329,329,'wait_tmem_full'),(334,334,'load_tmem'),(339,342,'release_sync'),(368,371,'smem_sync'),(377,379,'wait_group_read'),(381,384,'store_sync'),(390,390,'final_sync')]
labels=[x[2] for x in stages]
lines=base.splitlines()
lines[375]+='\n                        ::: "memory"\n                    );'
lines[376]='                    asm volatile(\n'+lines[376]
for a,b,name in stages:
    lines[a-1]='                const auto t_'+name+' = tick();\n'+lines[a-1]
    lines[b-1]+='\n                stats.'+name+' += tick() - t_'+name+';'
lines[202]+='''
    struct Stats { unsigned span, '''+', '.join(labels)+'''; };
    __device__ Stats stats_out[148*6];
    __device__ __forceinline__ unsigned tick(){
        asm volatile("" ::: "memory");
        unsigned t=static_cast<unsigned>(clock64());
        asm volatile("" :: "r"(t) : "memory");
        return t;
    }'''
lines[208]+='\n        Stats stats{}; const auto start_tick=tick();'
lines[391]+='''
        stats.span=tick()-start_tick;
        if (lane == 0) stats_out[bidx*6+warp]=stats;'''
out='\n'.join(lines).replace('launch_gemm_v10','launch_candidate')
out+='''
#include <cstdio>
#include <cstdlib>
void dump_stats(const char* file){
    Stats h[148*6];
    if(cudaMemcpyFromSymbol(h,stats_out,sizeof(h))!=cudaSuccess) std::exit(3);
    auto fp=std::fopen(file,"w");
    if(!fp) std::exit(4);
    std::fprintf(fp,"cta,warp,span,'''+','.join(labels)+'''\\n");
    for (int i=0;i<148*6;i++){
        const auto &s=h[i];
        std::fprintf(fp,"%d,%d,%u'''+',%u'*len(labels)+'''\\n",i/6,i%6,s.span,'''+','.join('s.'+x for x in labels)+''');
    }
    if(std::fclose(fp)) std::exit(5);
}
'''
Path('waits.cu').write_text(out)
