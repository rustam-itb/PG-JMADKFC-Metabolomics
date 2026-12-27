from pathlib import Path
import os,sys,json,itertools,time,traceback,hashlib
P=Path(__file__).resolve().parent; R=P.parent
os.environ.update(json.loads((R/'P10G4R5c_Factorial/environment_amd.json').read_text())['env'])
sys.path[:0]=[str(R/'FR1_implementation'),str(R/'P10G4R5eR4a_Operational')]
import fr_core as fr
import run_operational as op
import run_factorial as f
import run_e6b as b
import numpy as np, torch
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
DS=f.DS;SEED=100003;KEY=['dataset','mechanism','rate','seed','method'];GRID={f'T{i+1:02}':v for i,v in enumerate(itertools.product([1.5,2.,2.5],[.5,1.,2.]))};ROOT=fr.s.ROOT

def init():
 b.init(ROOT/'src', ROOT/'data'); fr.s.init()

def fit(job):
 d,mech,rate,seed,name=job;row=dict(zip(KEY,job));t=time.perf_counter()
 try:
  if name=='GI-full':
   q=f.fit((d,mech,rate,seed,'F11'));q.pop('cell',None);return dict(q,method=name)
  if name=='SC':
   q=op.fit((d,mech,rate,seed,'SC'));q.pop('cell',None);q['mask_sha256']=q.get('outer_mask_hash');return dict(q,method=name)
  if name not in GRID:
   return b.fit((d,mech,rate,seed,name,'primary'))
  with np.load(ROOT/'data'/f'{d}_prepared.npz',allow_pickle=False) as a: X=np.asarray(a['X_log'],float);source=str(a['source_sha256'])
  O=np.asarray(fr.s.run_one.generate_missingness(X,mech,rate,random_state=seed,gamma=3.)[1],bool)
  alpha,lam=GRID[name];m,S,audit=fr.fit_fr(np.where(O,X,0.),O,seed,alpha,lam)
  with np.load(ROOT/'data'/f'{d}_prepared.npz',allow_pickle=False) as a:y=np.asarray(a['y'],np.int64)
  from JMADKFC_diagnostic_worker import external_clustering_metrics
  pred=np.asarray(m.labels_);U=np.asarray(m.membership_); Z=np.asarray(m.latent_); rec=np.asarray(m.X_reconstructed_); T=(X-S['mu'])/S['sd'];err=m.completion_[~O]-T[~O];c1,m1,_=fr.s.concentration(torch.as_tensor(Z)); scores=external_clustering_metrics(y,pred)
  row.update(status='success',source_sha256=source,mask_sha256=audit['outer_hash'],alpha=alpha,lambda_cluster=lam,**{k:float(scores[k]) for k in ('ARI','NMI','ACC')},RMSE=float(np.sqrt(np.mean(err**2))),MAE=float(np.abs(err).mean()),observed_mse=float(np.mean((rec[O]-T[O])**2)),E_C=max(0,float(c1)/m.C0-1),E_m=max(0,float(m1)/m.m0-1),below_floor=float(np.asarray(m.epoch_records)[:,14].mean()),min_cluster=audit['min_cluster'],omega=audit['omega'],audit=audit,pred=pred.tolist(),membership=U.tolist())
 except Exception as e:row.update(status='failed',error=repr(e),traceback=traceback.format_exc())
 row['seconds']=time.perf_counter()-t;return row

def main():
 jobs=[(d,'MAR',.2,SEED,m) for m in [*GRID,'GI-full','SC',*b.CFG] for d in DS]
 plan={'scope':'development-only, one-seed MAR20 diagnostic; amendment to R4f, not full FR.1','seed':SEED,'grid':GRID,'fixed_baselines':b.CFG,'jobs':jobs,'source_hashes':{str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),R/'FR1_implementation/fr_core.py',ROOT/'locked_baselines.json']}}
 (P/'plan.json').write_text(json.dumps(plan,indent=2));path=P/'fits.jsonl';done=set()
 if path.exists(): done={tuple(x[k] for k in KEY) for x in map(json.loads,path.read_text().splitlines())}
 pending=[j for j in jobs if j not in done];n=int(sys.argv[1]) if len(sys.argv)>1 else len(pending)
 with path.open('a') as log,ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=init) as pool:
  for i,q in enumerate(pool.map(fit,pending[:n]),len(done)+1):
   log.write(json.dumps(q,allow_nan=False)+'\n');log.flush();print(i,len(jobs),q['method'],q['dataset'],q['status'],q.get('error',''),flush=True)
if __name__=='__main__':main()
