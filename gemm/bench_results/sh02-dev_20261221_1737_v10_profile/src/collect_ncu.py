for name in ('gemm_v10.cu','bench_gemm.cu'):
 print(name,hashlib.sha256(files[name]).hexdigest(),flush=True)
v=Path('gemm_v10.cu')
if not v.exists():v.write_bytes(files[v.name])
assert v.read_bytes()==files[v.name]
src=b'#define launch_gemm_v10 launch_candidate\n#include "'+str(v.resolve()).encode()+b'"\n'+files['bench_gemm.cu']
compile_cu(src,'v10')
for i in range(3):
 for k in (4096,64):
  if run(['./v10','4096','4096',str(k),'10','100','5'])!=0:raise SystemExit('baseline error')
for cache in ('none','all'):
 for k in (4096,64):
  for label,func in [('v10','gemm_v10'),('cutlass','device_kernel')]:
   stem=f'{label}_k{k}_{cache}'
   args=['ncu','--config-file','off','--section-folder','/usr/local/cuda-13.0/nsight-compute-2025.3.1/sections','--clock-control','none','--cache-control',cache,'--kernel-name-base','function','--kernel-name','regex:'+func,'--launch-skip','5','--launch-count','1','--set','full','--import-source','yes','--export',stem,'./v10','4096','4096',str(k),'10','100','5']
   rc=run(args,300)
   report=Path(stem+'.ncu-rep')
   if rc!=0 or not report.exists():raise SystemExit('NCU ERROR '+stem)
   print('SAVED',report,report.stat().st_size,hashlib.sha256(report.read_bytes()).hexdigest(),flush=True)
print('NCU_DONE',flush=True)

