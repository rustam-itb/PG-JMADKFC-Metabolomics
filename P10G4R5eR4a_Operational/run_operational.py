import sys,json,itertools,hashlib,time,traceback,warnings,random,multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
P=Path(__file__).resolve().parent; R=P.parent/'P10G4R5eR3_Confirmation';A=P.parent/'P10G4R5c_Factorial';sys.path.insert(0,str(R));import run_reliability as r
s=r.s
import numpy as np,torch
import run_factorial as f
from JMADKFC_diagnostic_worker import external_clustering_metrics
DS=f.DS; SEEDS=f.SEEDS; CONDS=list(itertools.product(['MAR','MNAR'],[.1,.2,.3]));CELLS=['GI_split','SC'];KEY=['dataset','mechanism','rate','seed']
def prepare(ds,mech,rate,seed,evaluation=False):
 with np.load(s.ROOT/'data'/f'{ds}_prepared.npz',allow_pickle=False) as data:X=np.asarray(data['X_log'],float);source=str(data['source_sha256'])
 O=np.asarray(s.run_one.generate_missingness(X,mech,rate,random_state=seed,gamma=3.)[1],bool);X=np.where(O,X,0.);M=O.copy();C=np.zeros_like(O);E=C.copy();rows=M.sum(1);cols=M.sum(0);target=round(.1*int(O.sum()));rng=np.random.default_rng(seed*100003+9719)
 for H in ([C,E] if evaluation else [C]):
  count=0
  for i,j in rng.permutation(np.argwhere(M)):
   if count>=target:break
   if rows[i]>1 and cols[j]>2:M[i,j]=False;H[i,j]=True;rows[i]-=1;cols[j]-=1;count+=1
  assert count==target
 assert np.array_equal(M|C|E,O) and not np.any(M&C|M&E|C&E) and not (O.any(1)&~M.any(1)).any() and cols.min()>=2
 S=s.observed_normalize(np.where(M,X,0.),M);mu=np.broadcast_to(S['mu'],X.shape);sd=np.broadcast_to(S['sd'],X.shape);cy=np.zeros_like(X);cy[C]=(X[C]-mu[C])/sd[C];ey=np.zeros_like(X);ey[E]=(X[E]-mu[E])/sd[E]
 return S,X,M,O,C,E,cy,ey,source

def fit(job):
 ds,mech,rate,seed,cell=job;row=dict(zip(KEY+['cell'],job));start=time.perf_counter()
 try:
  S,Xobs,M,O,C,E,cy,ey,source=prepare(ds,mech,rate,seed);X=S['X_obs'];random.seed(seed);np.random.seed(seed);s.set_torch_seed(seed);kw=s.run_one.make_model_kwargs(X.shape[1],seed,100,200);kw.update(alpha=2.5,lambda_cluster=1.)
  base=dict(mask_scale=.25,grad_cap=.5,min_sep_fraction=.25,variance_floor=.5,variance_weight=.1,burnin_epochs=50,completion_eta=.25,completion_clip=5.,**kw)
  model=r.Calibrated('SC' if cell=='SC' else 'GI',C,cy,**base)
  with warnings.catch_warnings(record=True) as warn:warnings.simplefilter('always');pred=model.fit_predict(X,M)
  U=np.asarray(model.membership_);Z=np.asarray(model.latent_);comp=model.completion_;rec=np.asarray(model.X_reconstructed_);V=np.asarray(model.centers_);c1,m1,_=s.concentration(torch.as_tensor(Z));records=np.asarray(model.epoch_records)
  assert all(np.isfinite(a).all() for a in [U,Z,comp,rec,V,records]) and all(torch.isfinite(p).all() for p in model.model_.parameters());assert np.array_equal(comp[M],model.observed_[M]) and np.array_equal(M,model.M_) and np.max(abs(U.sum(1)-1))<=1e-6 and U.min()>=0 and U.max()<=1+1e-6 and model.dynamic_updates_==149 and np.array_equal(pred,U.argmax(1))
  # Only after fitting load hidden reference and labels.
  with np.load(s.ROOT/'data'/f'{ds}_prepared.npz',allow_pickle=False) as data:T=np.asarray(data['X_log'],float);y=np.asarray(data['y'],np.int64)
  common=s.observed_normalize(Xobs,O);returned=comp*S['sd']+S['mu'];returned[O]=Xobs[O];assert np.array_equal(returned[O],Xobs[O]);err=(returned-T)[~O];errcommon=((returned-T)/common['sd'])[~O];errnative=comp[~O]-((T-S['mu'])/S['sd'])[~O];scores=external_clustering_metrics(y,pred);eig=np.linalg.svd(Z-Z.mean(0),compute_uv=False)**2;eig/=eig.sum()
  row.update(status='success',source_sha256=source,outer_mask_hash=s.hasharr(O.astype('uint8')),train_hash=s.hasharr(M.astype('uint8')),cal_hash=s.hasharr(C.astype('uint8')),pretrain_hash=s.hasharr(model.pretrain),cal_count=int(C.sum()),train_count=int(M.sum()),outer_count=int(O.sum()),min_train_row=int(M.sum(1).min()),min_train_feature=int(M.sum(0).min()),**{k:float(scores[k]) for k in ('ARI','NMI','ACC')},RMSE=float(np.sqrt(np.mean(errcommon**2))),MAE=float(np.mean(abs(errcommon))),native_RMSE=float(np.sqrt(np.mean(errnative**2))),log_RMSE=float(np.sqrt(np.mean(err**2))),log_MAE=float(np.mean(abs(err))),observed_mse=float(np.mean((rec[M]-X[M])**2)),observed_common_mse=float(np.mean((((rec*S['sd']+S['mu']-T)/common['sd'])[M])**2)),C0=model.C0,m0=model.m0,C_final=float(c1),m_final=float(m1),E_C=max(0,float(c1)/model.C0-1),E_m=max(0,float(m1)/model.m0-1),effective_rank=float(np.exp(-np.sum(eig*np.log(np.clip(eig,1e-30,None))))),below_floor=float(records[:,14].mean()),mean_scale=float(records[:,3].mean()),entropy=float(np.mean(-np.sum(U*np.log(np.clip(U,1e-12,1)),1))/np.log(2)),sharpness=float(2*np.abs(U-.5).mean()),min_cluster=int(np.bincount(pred,minlength=2).min()),dynamic_updates=int(model.dynamic_updates_),weight=float(model.frozen_weight) if cell=='SC' else .5,cal_RMSE=float(np.sqrt(np.mean((comp[C]-cy[C])**2))),outer_preserved=True,train_preserved=True,membership=U.tolist(),pred=pred.tolist(),decoded_prototypes=model.decoded_prototypes_.tolist(),final_latent=Z.tolist(),completed_hash=s.hasharr(comp),restored_log_hash=s.hasharr(returned),outer_estimates_log=returned[~O].tolist(),warning_count=len(warn),warning_messages=[str(w.message) for w in warn])
 except Exception as e:row.update(status='failed',error=repr(e),traceback=traceback.format_exc())
 row['seconds']=time.perf_counter()-start;return row

def main():
 s.init();arch=[x for x in map(json.loads,(A/'fits_c.jsonl').open()) if x['cell']=='F11'];archmap={tuple(x[k] for k in KEY):x for x in arch};assert len(archmap)==len(arch)==300
 splitchecks=[]
 for d in r.s.DS:
  args=(d,'MAR',.2,99401);S,X,M,O,C,E,cy,ey,source=prepare(*args,evaluation=True);old=r.setting(*args);fields=[S['X_obs'],M,O,C,E,cy,ey[E],source];assert all(np.array_equal(a,b,equal_nan=True) if isinstance(a,np.ndarray) else a==b for a,b in zip(fields,old));splitchecks.append(d)
 (P/'split_audit.json').write_text(json.dumps(splitchecks));print('split audit 3/3',flush=True)
 jobs=[(d,m,.2,SEEDS[0],'F11') for d,m in itertools.product(DS,['MAR','MNAR'])];checks=[]
 with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=s.init) as pool:
  for new in pool.map(f.fit,jobs):
   old=archmap[tuple(new[k] for k in KEY)];diff=[k for k in old if k!='seconds' and old[k]!=new.get(k)];checks.append(dict(key=[new[k] for k in KEY],different=diff,exact=not diff and new['status']=='success'))
 (P/'GI_replay.json').write_text(json.dumps(checks,indent=2));reuse=all(q['exact'] for q in checks);print('GI replay',sum(q['exact'] for q in checks),'/10',flush=True)
 if reuse:
  with (P/'GI_full.jsonl').open('x') as out:
   for x in arch:x['cell']='GI_full';out.write(json.dumps(x,allow_nan=False)+'\n')
 else:
  jobs=[(d,m,t,seed,'F11') for seed,d,(m,t) in itertools.product(SEEDS,DS,CONDS)]
  with (P/'GI_full.jsonl').open('x') as out,ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=s.init) as pool:
   for i,fu in enumerate(as_completed([pool.submit(f.fit,j) for j in jobs]),1):
    x=fu.result();x['cell']='GI_full';out.write(json.dumps(x,allow_nan=False)+'\n');out.flush();print('GI full',i,x['status'],flush=True)
 jobs=[(d,m,t,seed,c) for seed,d,(m,t),c in itertools.product(SEEDS,DS,CONDS,CELLS)]
 with (P/'fits.jsonl').open('x') as out,ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=s.init) as pool:
  for i,fu in enumerate(as_completed([pool.submit(fit,j) for j in jobs]),1):
   x=fu.result();out.write(json.dumps(x,allow_nan=False)+'\n');out.flush();print(i,len(jobs),x['status'],x.get('error',''),flush=True)
 print('DONE',flush=True)
if __name__=='__main__':main()
