import os, sys, json, hashlib, platform, pathlib, subprocess, importlib.metadata as md
import numpy as np, torch, scipy, sklearn, pandas, threadpoolctl
P=pathlib.Path(__file__).resolve().parent

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def fingerprint(full=False):
 envkeys=['PYTHONHASHSEED','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','MKL_DYNAMIC','OMP_DYNAMIC','MKL_CBWR','OPENBLAS_CORETYPE','ATEN_CPU_CAPABILITY','CUDA_VISIBLE_DEVICES']
 pools=threadpoolctl.threadpool_info();info={'python':sys.version,'python_executable':sys.executable,'platform':platform.platform(),'libc':platform.libc_ver(),'torch':str(torch.__version__),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'pandas':pandas.__version__,'threadpoolctl':md.version('threadpoolctl'),'torch_cpu_capability':torch.backends.cpu.get_cpu_capability(),'torch_threads':torch.get_num_threads(),'torch_interop_threads':torch.get_num_interop_threads(),'deterministic':torch.are_deterministic_algorithms_enabled(),'mkldnn_enabled':torch.backends.mkldnn.enabled,'default_dtype':str(torch.get_default_dtype()),'env':{k:os.environ.get(k) for k in envkeys},'threadpools':pools}
 if full:
  info['torch_config']=torch.__config__.show();info['numpy_config']=np.show_config(mode='dicts');info['cpuinfo']=subprocess.check_output(['lscpu'],text=True);info['cpu_max']=pathlib.Path('/sys/fs/cgroup/cpu.max').read_text().strip();info['affinity']=sorted(os.sched_getaffinity(0));info['binaries']={str(p):sha(p) for p in set([pathlib.Path(sys.executable).resolve(),pathlib.Path(torch.__file__).parent/'lib/libtorch_cpu.so',pathlib.Path(torch.__file__).parent/'lib/libtorch_python.so',pathlib.Path(np._core._multiarray_umath.__file__),pathlib.Path(scipy.linalg._fblas.__file__),*(pathlib.Path(t['filepath']) for t in pools)]) if p.is_file()};info['pip_freeze']=subprocess.check_output([sys.executable,'-m','pip','freeze','--all'],text=True)
 return info
