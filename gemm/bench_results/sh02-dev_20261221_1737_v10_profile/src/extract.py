import os,sys,tarfile,subprocess as sp,io
from pathlib import Path
os.chdir('/tmp/sg-v10-b300-22146c-1737')
os.environ.update(HOME=os.getcwd(),TMPDIR=os.getcwd(),CUDA_CACHE_DISABLE="1",NV_COMPUTE_PROFILER_DISABLE_STOCK_FILE_DEPLOYMENT="1",PYTHONDONTWRITEBYTECODE="1")
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:
 for report in sorted(Path('.').glob('*.ncu-rep')):
  for suffix,args in [('raw.csv',['--page','raw','--csv','--print-units','base']),('details.txt',['--page','details']),('cuda.txt',['--page','source','--print-source','cuda'])]:
   if suffix=='cuda.txt' and '_all' in str(report): continue
   res=sp.run(['/usr/local/cuda/bin/ncu','--import',str(report),*args],stdout=sp.PIPE)
   data=res.stdout
   if res.returncode:print(data[:350],file=sys.stderr);continue
   ti=tarfile.TarInfo(report.stem+'.'+suffix)
   ti.size=len(data)
   t.addfile(ti,io.BytesIO(data))
   print(ti.name,len(data),file=sys.stderr)

