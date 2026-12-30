from pathlib import Path
src=Path(__file__).resolve().parent
v=(src/'gemm_v10.cu').read_text().splitlines()
assert 'wait_mbar(full_bar' in v[265] and 'tmem_dealloc' in v[345]
fields="setup role wait_empty issue_tma wait_tmem_empty wait_full issue_mma wait_tmem_full load_tmem release_tmem convert_smem store_group store_sync alloc dealloc tail".split()
before={};after={}
def wrap(first,last,field):
    i=' '*(len(v[first-1])-len(v[first-1].lstrip()))
    before[first]=i+'begin = tick();'
    after[last]=i+'s.'+field+' += tick() - begin;'
before[191]='''    using cycles_t = unsigned long long;
    struct Counters {
        cycles_t '''+', '.join(fields)+''';
    };
    __device__ Counters measured[CtaNum][6];
    __device__ __forceinline__ cycles_t tick(){
        asm volatile("" ::: "memory");
        cycles_t t = clock64();
        asm volatile("" :: "l"(t) : "memory");
        return t;
    }
'''
after[191]='''        const cycles_t entry = tick();
        Counters s{};
        cycles_t begin;'''
wrap(235,235,'alloc')
after[238]='''        const cycles_t role_start = tick();
        s.setup = role_start - entry;'''
wrap(248,248,'wait_empty')
wrap(249,251,'issue_tma')
wrap(264,264,'wait_tmem_empty')
wrap(266,266,'wait_full')
wrap(267,279,'issue_mma')
wrap(299,299,'wait_tmem_full')
wrap(300,304,'load_tmem')
wrap(305,314,'release_tmem')
wrap(316,325,'convert_smem')
wrap(327,333,'store_group')
wrap(335,338,'store_sync')
before[344]='''        const cycles_t role_end = tick();
        s.role = role_end - role_start;'''
before[345]='''        const cycles_t synced = tick();
        s.tail = synced - role_end;'''
after[346]='''        if(warp == 0) s.dealloc = tick() - synced;
        if(lane == 0) measured[bidx][warp] = s;'''
parts=[]
for i,line in enumerate(v,1):
 if i in before: parts.append(before[i])
 parts.append(line)
 if i in after: parts.append(after[i])
parts.append(r'''
void dump_clock(int m, int n, int k){
    Counters host[CtaNum][6];
    if(cudaMemcpyFromSymbol(host, measured, sizeof(host)) != cudaSuccess) std::abort();
    const unsigned count = (m/kBlockM)*(n/kBlockN);
    std::printf("FIELDS k,cta,warp,tasks,tiles,'''+','.join(fields)+r'''\n");
    for(unsigned c=0;c<CtaNum;c++){
        const unsigned tasks = (count+CtaNum-1-c)/CtaNum;
        for(unsigned w=0;w<6;w++){
            const auto &s=host[c][w];
            std::printf("CLOCK %d,%u,%u,%u,%u'''+',%llu'*len(fields)+r'''\n",k,c,w,tasks,tasks*(k/kBlockK),
                '''+', '.join('s.'+x for x in fields)+''');
        }
    }
}''')
(src/'v10_clock.cu').write_text('#include <cstdio>\n#include <cstdlib>\n'+'\n'.join(parts)+'\n')
b=(src/'bench_gemm.cu').read_text()
b=b.replace('    if (workspace) CHECK(cudaFree(workspace));','    dump_clock(m, n, k);\n    if (workspace) CHECK(cudaFree(workspace));')
(src/'bench_clock.cu').write_text(b)
