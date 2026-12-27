import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import argparse,sys,json,hashlib,time,random,traceback,warnings,platform
from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd,torch
import run_e6a as b
import run_e4v234 as pg
P=Path(__file__).parent
SEEDS=[80101,81101,82103,83117,84121,85121,86131,87133,88141,89153]
DS=['MTBLS161','MTBLS404','human_cachexia']
KEY=['dataset','mechanism','rate','seed','method','configuration']
load=lambda n:json.loads((P/n).read_text())
CFG=load('locked_baselines.json');DEFAULT=load('default_baselines.json');ALT=load('fairness_sensitivity_configs.json');PC=load('pg_candidate_configuration.json')
PAIRS=[('PG-JMADKFC','primary')]+[(m,'primary') for m in CFG]+[(m,'default') for m in DEFAULT]+[(m,'alternative') for m,v in ALT.items() if v['parameters'] not in (CFG[m],DEFAULT[m])]
assert len(PAIRS)==35
DATA=None

def init(src,data):
 global DATA
 b.init(src,data);DATA=Path(data)
 import run_one
 assert DATA.name=='data'
 run_one.ROOT=DATA.parent

def fit(job):
 import JMADKFC_diagnostic_worker as w
 ds,mech,rate,seed,method,conf=job;r=dict(zip(KEY,job));start=time.perf_counter();path=DATA/(ds+'_prepared.npz')
 try:
  if method=='PG-JMADKFC':
   p=pg.fit((ds,mech,rate,seed,'R11'));p.pop('cell',None);r.update(p);r.update(method=method,configuration=conf,warning_count=0,warning_types=[]);return r
  with np.load(path,allow_pickle=False) as f:Xlog=np.asarray(f['X_log'],float);source=str(f['source_sha256'])
  _,M=w.generate_missingness(Xlog,mech,rate,random_state=int(seed),gamma=3.);M=np.asarray(M,bool);S=w.observed_normalize(Xlog,M);X=S['X_obs'];assert np.array_equal(M,np.isfinite(X))
  cfg=CFG[method] if conf=='primary' else DEFAULT[method] if conf=='default' else ALT[method]['parameters']
  random.seed(seed);np.random.seed(seed);w.set_torch_seed(seed)
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always');model=b.make_model(method,cfg,X.shape[1],seed,X);pred=np.asarray(model.fit_predict(X,M) if method in w.MASK_BASELINES else model.fit_predict(X),int)
  U=np.asarray(model.q_ if method.endswith('DEC') else model.membership_,float);assert U.shape==(len(X),2) and np.isfinite(U).all() and U.min()>=-1e-8 and U.max()<=1+1e-6 and np.max(np.abs(U.sum(1)-1))<1e-5 and np.array_equal(pred,U.argmax(1))
  comp=getattr(model,'X_completed_',None);rmse=mae=vr=None
  if comp is not None:
   comp=np.asarray(comp,float);assert comp.shape==X.shape and np.isfinite(comp).all() and np.allclose(comp[M],X[M],rtol=1e-6,atol=1e-6);T=S['X_truth_scaled'];err=comp[~M]-T[~M];rmse=float(np.sqrt(np.mean(err**2)));mae=float(np.mean(np.abs(err)));vs=[];vt=[]
   for j in range(M.shape[1]):
    h=~M[:,j]
    if h.sum()>=2:vs.append(np.var(comp[h,j]));vt.append(np.var(T[h,j]))
   vr=float(sum(vs)/max(sum(vt),1e-12))
  assert (comp is None)==method.endswith('PDS')
  with np.load(path,allow_pickle=False) as f:y=np.asarray(f['y'],np.int64)
  scores=w.external_clustering_metrics(y,pred);sizes=np.bincount(pred,minlength=2)
  r.update(status='success',source_sha256=source,mask_sha256=hashlib.sha256(M.astype(np.uint8).tobytes()).hexdigest(),**{k:float(scores[k]) for k in ('ARI','NMI','ACC')},RMSE=rmse,MAE=mae,hidden_variance_ratio=vr,min_cluster=int(sizes.min()),entropy=float(np.mean(-np.sum(U*np.log(np.clip(U,1e-12,1)),1))/np.log(2)),sharpness=float(2*np.abs(U-.5).mean()),membership=U.tolist(),pred=pred.tolist(),seconds=time.perf_counter()-start,warning_count=len(caught),warning_types=sorted(set(z.category.__name__ for z in caught)))
 except Exception as e:r.update(status='failed',error=repr(e),traceback=traceback.format_exc(),seconds=time.perf_counter()-start)
 return r

def main():
 a=argparse.ArgumentParser();a.add_argument('--src',type=Path,required=True);a.add_argument('--data',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--workers',type=int,default=4);a.add_argument('--datasets',nargs='+',default=DS);a.add_argument('--seeds',nargs='+',type=int,default=SEEDS);a.add_argument('--primary-only',action='store_true');x=a.parse_args();x.out.mkdir(exist_ok=True,parents=True);init(x.src,x.data)
 pairs=PAIRS[:16] if x.primary_only else PAIRS
 jobs=[(d,m,r,s,*p) for s,d,m,r in product(x.seeds,x.datasets,['MAR','MNAR'],[.1,.2,.3]) for p in pairs];checkpoint=x.out/'fits.jsonl';rows=[json.loads(l) for l in checkpoint.read_text().splitlines() if l.strip()] if checkpoint.exists() else [];done={tuple(r[k] for k in KEY) for r in rows};assert len(done)==len(rows) and done.issubset(set(jobs))
 (x.out/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__),workers=x.workers,planned=len(jobs),seeds=x.seeds,datasets=x.datasets),indent=2));print('planned',len(jobs),'resuming',len(rows),flush=True)
 with checkpoint.open('a') as log,ProcessPoolExecutor(max_workers=x.workers,initializer=init,initargs=(x.src,x.data)) as pool:
  for f in as_completed([pool.submit(fit,j) for j in jobs if j not in done]):
   r=f.result();rows.append(r);log.write(json.dumps(r,allow_nan=False)+'\n');log.flush()
   if len(rows)%30==0 or r['status']!='success':print(len(rows),'/',len(jobs),r['method'],r['status'],r.get('error',''),flush=True)
if __name__=='__main__':main()
