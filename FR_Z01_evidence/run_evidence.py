from pathlib import Path
import sys,json,itertools,hashlib,time,traceback,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
P=Path(__file__).resolve().parent; R=P.parent
sys.path.insert(0,str(R/'FR_targeted3'))
import run_targeted as t
p=t.p;fr=p.fr
import numpy as np,torch
DEV=[100003,100019,100043]
NEW=[120011,120017,120041,120047,120049,120067,120077,120079,120091,120097]
BASE=list(p.b.CFG)
CONTROL=['AE_only','decoded_OCS_only','fixed_half','F00','F01','F10']
orig_weight=fr.pooled_weight;orig_params=fr.params;orig_step=fr.s.Controlled._optimizer_step_diagnostic
class NoCompletion(fr.s.Controlled):
 def _update_dynamic_completion(self,*args,**kw):return

def control(job):
 d,mech,rate,seed,name=job; row=dict(zip(p.KEY,job)); start=time.perf_counter()
 def params(*args,**kw):
  q=orig_params(*args,**kw);q['variance_weight']=1.;return q
 def step(self,*args,**kw):
  self._ratio_cap=.75;return t.bounded_step(self,*args,**kw)
 fr.params=params;fr.s.Controlled._optimizer_step_diagnostic=step
 try:
  with np.load(p.ROOT/'data'/f'{d}_prepared.npz',allow_pickle=False) as a:X=np.asarray(a['X_log'],float);source=str(a['source_sha256'])
  O=np.asarray(fr.s.run_one.generate_missingness(X,mech,rate,random_state=seed,gamma=3.)[1],bool);Xobs=np.where(O,X,0.)
  lam=0. if name in ('F00','F10') else 2.
  if name in ('F00','F01'):
   S=fr.s.observed_normalize(Xobs,O);m=NoCompletion('I1_mu1_k0.75',**(params(X.shape[1],seed,2.5,lam,200)|{'burnin_epochs':199}));m.fit(S['X_obs'],O); assert m.dynamic_updates_==0 and np.all(m.completion_[~O]==0);omega=None
  else:
   if name in ('AE_only','decoded_OCS_only','fixed_half'):
    w={'AE_only':1.,'decoded_OCS_only':0.,'fixed_half':.5}[name];fr.pooled_weight=lambda pool:w
   m,S,audit=fr.fit_fr(Xobs,O,seed,2.5,lam);omega=audit['omega']
  U=np.asarray(m.membership_);pred=np.asarray(m.labels_);T=(X-S['mu'])/S['sd'];err=m.completion_[~O]-T[~O];e=np.asarray(m.epoch_records);assert np.isfinite(U).all() and np.isfinite(m.completion_).all() and np.max(abs(U.sum(1)-1))<=1e-6 and np.array_equal(m.completion_[O],m.observed_[O])
  with np.load(p.ROOT/'data'/f'{d}_prepared.npz',allow_pickle=False) as a:y=np.asarray(a['y'],np.int64)
  from JMADKFC_diagnostic_worker import external_clustering_metrics
  sc=external_clustering_metrics(y,pred);row.update(status='success',source_sha256=source,mask_sha256=fr.s.hasharr(O.astype('uint8')),**{k:float(sc[k]) for k in ('ARI','NMI','ACC')},RMSE=float(np.sqrt(np.mean(err**2))),MAE=float(np.abs(err).mean()),min_cluster=int(np.bincount(pred,minlength=2).min()),updates=m.dynamic_updates_,observed_mse=float(np.mean((np.asarray(m.X_reconstructed_)[O]-T[O])**2)),below_floor=float(e[:,14].mean()),omega=omega,pred=pred.tolist(),membership=U.tolist())
 except Exception as ex:row.update(status='failed',error=repr(ex),traceback=traceback.format_exc())
 finally:fr.params=orig_params;fr.pooled_weight=orig_weight;fr.s.Controlled._optimizer_step_diagnostic=orig_step
 row['seconds']=time.perf_counter()-start;return row

def confirm(job):
 if job[-1]=='Z01':return t.fit(job)
 return p.fit(job)

def main():
 stage=sys.argv[1];assert stage in ('control','confirm');old=R/'FR1_multiseed'; assert json.loads((old/'plan.json').read_text())['fixed_baselines']==p.b.CFG
 if stage=='control':jobs=[(d,m,.2,s,c) for c in CONTROL for s,m in itertools.product(DEV,['MAR','MNAR']) for d in p.DS]; fn=control
 else:
  for f in R.rglob('*.jsonl'):
   if P in f.parents:continue
   with f.open() as stream:
    for line in stream:
     try:q=json.loads(line)
     except Exception:continue
     assert q.get('seed') not in NEW,(f,q.get('seed'))
  jobs=[(d,m,.2,s,c) for s in NEW for d,m,c in itertools.product(p.DS,['MAR','MNAR'],['Z01',*BASE])];fn=confirm
 plan=dict(stage=stage,candidate='Z01',params=[2.5,2.,1.,.75],fixed_baselines=p.b.CFG,baseline_ledger_sha256=hashlib.sha256((old/'fits.jsonl').read_bytes()).hexdigest(),jobs=jobs,selection='Z01 selected in preceding turn based on engineering balance. No new-seed outcomes used for selection; all outcomes retained. New seeds same cohorts, not external validation.',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source_Z01_sha256=hashlib.sha256((R/'FR_targeted3/run_targeted.py').read_bytes()).hexdigest(),primary='Mean paired ARI by seed block; two-sided exact sign-flip and Holm correction over 15 comparisons, same-cohort seed confirmation; no optional stopping based on outcomes.')
 path=P/f'plan_{stage}.json';path.write_text(json.dumps(plan,indent=2));out=P/f'fits_{stage}.jsonl';done=set()
 if out.exists():done={tuple(q[k] for k in p.KEY) for q in map(json.loads,out.read_text().splitlines())}
 pending=[j for j in jobs if j not in done];n=int(sys.argv[2]) if len(sys.argv)>2 else len(pending)
 with out.open('a') as f,ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=p.init) as pool:
  for i,fu in enumerate(as_completed([pool.submit(fn,j) for j in pending[:n]]),len(done)+1):
   q=fu.result();f.write(json.dumps(q,allow_nan=False)+'\n');f.flush()
   if i%30==0 or q['status']!='success':print(stage,i,len(jobs),q['method'],q['status'],q.get('error',''),flush=True)
 print('DONE',stage,flush=True)
if __name__=='__main__':main()
