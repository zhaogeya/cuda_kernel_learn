for name in ('v10_clock.cu','bench_clock.cu'):
 print(name,hashlib.sha256(files[name]).hexdigest(),flush=True)
src=b'#define launch_gemm_v10 launch_candidate\n'+files['v10_clock.cu']+b'\n'+files['bench_clock.cu']
compile_cu(src,'clock_v10')
for i in range(5):
 for k in (4096,64):
  print("SAMPLE",i+1,k,flush=True)
  if run(['./clock_v10','4096','4096',str(k),'10','100','5'])!=0:raise SystemExit("clock validation failed")
print("CLOCK_DONE",flush=True)

