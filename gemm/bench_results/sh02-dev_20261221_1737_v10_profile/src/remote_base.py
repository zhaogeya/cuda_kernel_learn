import os,sys,resource,tarfile,hashlib,subprocess as sp, posixpath as pp,re,time
from pathlib import Path
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
os.umask(0o077)
root=Path('/tmp/sg-v10-b300-22146c-1737')
root.mkdir(mode=0o700,exist_ok=True)
os.chdir(root)
os.environ.update(CUDA_VISIBLE_DEVICES="GPU-3eafce58-3bda-810c-2368-f52127734d4d",HOME=str(root),TMPDIR=str(root),CUDA_CACHE_DISABLE="1",NV_COMPUTE_PROFILER_DISABLE_STOCK_FILE_DEPLOYMENT="1",PYTHONDONTWRITEBYTECODE="1",PATH="/usr/local/cuda/bin:"+os.environ['PATH'])
print('START',time.ctime(),root,flush=True)
files={}
with tarfile.open(mode='r|gz',fileobj=sys.stdin.buffer) as tar:
 for z in tar:
  if z.isfile() and not pp.basename(z.name).startswith('.'):
   files[z.name]=tar.extractfile(z).read()
heads={re.sub('^(tools/util/)?include/','',k):v for k,v in files.items() if k.startswith(('include/','tools/util/include/'))}
def mem(name):
 fd=os.memfd_create(pp.basename(name))
 return fd, f'/proc/{os.getpid()}/fd/{fd}'
fds={s:mem(s) for s in heads}
def patch(name,data):
 def rewrite(m):
  key=m[3].decode()
  local=pp.normpath(pp.join(pp.dirname(name),key))
  if m[2]==b'"' and local in fds: key=local
  if key not in fds:return m[0]
  return m[1]+b'"'+fds[key][1].encode()+b'"'
 return re.sub(rb'^([ \t]*#[ \t]*include[ \t]*)(["<])([^">]+)[">]',rewrite,data,flags=re.M)
for name,(fd,path) in fds.items():
 os.write(fd,patch(name,heads[name]))
 os.lseek(fd,0,0)
def compile_cu(src,exe,flags=[]):
 fd,path=mem('driver.cu')
 os.write(fd,patch('',src))
 os.lseek(fd,0,0)
 print('BUILD',exe,len(heads),'in-memory headers',flush=True)
 sp.run(['nvcc','-O3','-std=c++17','-lineinfo','-gencode=arch=compute_103a,code=sm_103a','--expt-relaxed-constexpr','-Xptxas=-v',*flags,'-x','cu',path,'-lcuda','-o',exe],check=True)
def idle():
 r=sp.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-gpu=name,memory.used,utilization.gpu,clocks.sm,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip()
 print('CHECK',time.ctime(),r,flush=True)
 if int(r.split(',')[1])>32:raise SystemExit('GPU in use')
def run(args,timeout=180):
 idle()
 print('RUN',*args,flush=True)
 return sp.run(args,timeout=timeout).returncode

