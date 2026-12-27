import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,argparse,json,hashlib,time,traceback,random,platform
from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd,torch
from threadpoolctl import threadpool_limits
P=Path(__file__).parent;C=json.loads((P/'configurations.json').read_text());DS=['MTBLS161','MTBLS404','human_cachexia'];KEY=['dataset','mechanism','rate','seed','method','config'];LIMIT=None;DATA=None
def init(src,data):
 global LIMIT,DATA
 sys.path.insert(0,str(src));DATA=Path(data);torch.set_num_threads(1);LIMIT=threadpool_limits(limits=1)
def mask_subset(M,seed,fraction=.1):
 rng=np.random.default_rng(seed);H=np.zeros_like(M,dtype=bool)
 for j in range(M.shape[1]):
  idx=np.flatnonzero(M[:,j]);n=min(len(idx)-2,max(1,int(round(fraction*len(idx)))))
  if n>0:H[rng.choice(idx,n,replace=False),j]=True
 return H
def make_model(method,cfg,d,seed,X):
 import JMADKFC_diagnostic_worker as w
 cfg=cfg.copy();common=dict(n_clusters=2,random_state=int(seed));alpha=cfg.pop('alpha',2.);imkw={}
 if 'n_neighbors' in cfg:imkw['n_neighbors']=cfg.pop('n_neighbors')
 if 'impute_iter' in cfg:imkw['max_iter']=cfg.pop('impute_iter')
 if method in ['FCM-Mean','FCM-Median','FCM-KNN','FCM-MICE']:return w.ImputationFCMBaseline(imputation=method.split('-')[1].lower(),alpha=alpha,fcm_max_iter=300,fcm_tol=1e-5,**common,**imkw)
 if method in ('FCM-PDS','FCM-OCS'):return w.IncompleteFCMBaseline(strategy=method.split('-')[1].lower(),alpha=alpha,max_iter=300,tol=1e-5,**common,**({'init_completion':'mean'} if method.endswith('OCS') else {}))
 if method.startswith('VKFCM'):return w.VKFCM_K_LP_Baseline(strategy=method.split('-')[-1].lower(),alpha=alpha,max_iter=300,tol=1e-5,**common,**({'init_completion':'mean'} if method.endswith('OCS') else {}))
 if method=='KFCM':
  f=cfg['sigma_factor'];sigma=None if f==1 else f*w.KernelFuzzyCMeans(2)._estimate_sigma(w.mean_impute(X));return w.KFCMBaseline(imputation='mean',alpha=alpha,sigma=sigma,max_iter=300,tol=1e-5,**common)
 imp,model=method.split('+') if '+' in method else ('mean',method);imp=imp.lower();p=cfg.pop('latent_dim');p=min(10,max(2,d//4)) if p=='default' else p
 common.update(imputation=imp,latent_dim=p,hidden_dims=(128,64),pretrain_epochs=100,weight_decay=1e-5,verbose=False,device='cpu')
 if model=='DFCM':return w.DFCMBaseline(alpha=alpha,joint_epochs=200,tol=1e-5,**common,**cfg,**imkw)
 if model=='DEC':return w.DECBaseline(dec_epochs=200,tol=1e-4,**common,**cfg,**imkw)
 raise ValueError(method)
def fit(job):
 import JMADKFC_diagnostic_worker as w
 ds,mech,rate,seed,method,config=job;r=dict(zip(KEY,job));start=time.perf_counter()
 try:
  with np.load(DATA/(ds+'_prepared.npz'),allow_pickle=False) as f:Xlog=np.asarray(f['X_log'],float);source=str(f['source_sha256'])
  _,M=w.generate_missingness(Xlog,mech,rate,random_state=int(seed),gamma=3.);M=np.asarray(M,bool);orig=M.copy();H=mask_subset(M,seed+985321,.1);M=M&~H
  mu=np.sum(np.where(M,Xlog,0.),axis=0)/M.sum(0);scale=np.sqrt(np.sum(np.where(M,Xlog-mu,0.)**2,axis=0)/M.sum(0));scale=np.where(scale<=1e-12,1,scale);X=np.where(M,(Xlog-mu)/scale,np.nan)
  random.seed(seed);np.random.seed(seed);w.set_torch_seed(seed);model=make_model(method,C[method][config],X.shape[1],seed,X)
  pred=np.asarray(model.fit_predict(X,M) if method in w.MASK_BASELINES else model.fit_predict(X),int);U=np.asarray(model.q_ if method.endswith('DEC') else model.membership_,float)
  assert U.shape==(len(X),2) and np.isfinite(U).all() and U.min()>=-1e-8 and U.max()<=1+1e-6 and np.max(np.abs(U.sum(1)-1))<1e-5 and np.array_equal(pred,U.argmax(1))
  comp=getattr(model,'X_completed_',None);rmse=mae=None
  if comp is not None:
   comp=np.asarray(comp,float);assert comp.shape==X.shape and np.isfinite(comp).all() and np.allclose(comp[M],X[M],rtol=1e-6,atol=1e-6);err=comp[H]-((Xlog-mu)/scale)[H];rmse=float(np.sqrt(np.mean(err**2)));mae=float(np.mean(np.abs(err)))
  assert (comp is None)==method.endswith('PDS')
  sizes=np.bincount(pred,minlength=2);r.update(status='success',source_sha256=source,mask_sha256=hashlib.sha256(orig.astype(np.uint8).tobytes()).hexdigest(),fit_mask_sha256=hashlib.sha256(M.astype(np.uint8).tobytes()).hexdigest(),inner_n=int(H.sum()),inner_rmse=rmse,inner_mae=mae,min_cluster=int(sizes.min()),entropy=float(np.mean(-np.sum(U*np.log(np.clip(U,1e-12,1)),1))/np.log(2)),sharpness=float(2*np.abs(U-.5).mean()),membership=U.tolist(),pred=pred.tolist(),seconds=time.perf_counter()-start)
 except Exception as e:r.update(status='failed',error=repr(e),traceback=traceback.format_exc(),seconds=time.perf_counter()-start)
 return r
def main():
 p=argparse.ArgumentParser();p.add_argument('--src',required=True,type=Path);p.add_argument('--data',required=True,type=Path);p.add_argument('--phase',choices=['screen','confirmation'],required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();init(a.src,a.data)
 out=P/a.phase;out.mkdir(exist_ok=True);pairs=[(m,c) for m,v in C.items() for c in v] if a.phase=='screen' else [(m,c) for m,v in json.loads((P/'selected.json').read_text()).items() if v['config'] is not None for c in sorted({'C00',v['config']})]
 seeds,rates=([13579,24681],[.2]) if a.phase=='screen' else ([35791,46802,57913],[.1,.3]);jobs=[(*x,*y) for x in product(DS,['MAR','MNAR'],rates,seeds) for y in pairs];checkpoint=out/'fits.jsonl';rows=[json.loads(l) for l in checkpoint.read_text().splitlines()] if checkpoint.exists() else [];done={tuple(r[k] for k in KEY) for r in rows};assert len(done)==len(rows) and done.issubset(set(jobs));(out/'environment.json').write_text(json.dumps({'python':platform.python_version(),'numpy':np.__version__,'torch':str(torch.__version__),'workers':a.workers,'planned':len(jobs)},indent=2));print('planned',len(jobs),'resuming',len(rows),flush=True)
 with checkpoint.open('a') as log,ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(a.src,a.data)) as pool:
  for f in as_completed([pool.submit(fit,j) for j in jobs if j not in done]):
   r=f.result();rows.append(r);log.write(json.dumps(r,allow_nan=False)+'\n');log.flush()
   if len(rows)%20==0 or r['status']!='success':print(len(rows),'/',len(jobs),r['method'],r['status'],r.get('error',''),flush=True)
if __name__=='__main__':main()
