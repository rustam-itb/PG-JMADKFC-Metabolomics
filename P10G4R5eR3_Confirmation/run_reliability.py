import sys,json,itertools,multiprocessing as mp,warnings,time,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
P=Path(__file__).resolve().parent;A=P.parent/'P10G4R5c_Factorial';sys.path.insert(0,str(A));import run_screen as s
import numpy as np,torch
from reliability import coefficients
Original=s.Controlled
CELLS=['GI','AE','SC','SF','SS'];SEEDS=[99401,99503,99607];CONDS=[('MAR',.1),('MAR',.3),('MNAR',.1),('MNAR',.3),('CORRELATED',.2),('CORRELATED',.4)]

def setting(ds,mech,rate,seed):
 with np.load(s.ROOT/'data'/f'{ds}_prepared.npz',allow_pickle=False) as f:X=np.asarray(f['X_log'],float);source=str(f['source_sha256'])
 gen=s.run_e7.generate if mech=='CORRELATED' else s.run_one.generate_missingness
 O=np.asarray(gen(X,mech,rate,random_state=seed,gamma=3.)[1],bool)
 X=np.where(O,X,0.);M=O.copy();C=np.zeros_like(O);E=C.copy();rows=M.sum(1);cols=M.sum(0);target=round(.1*int(O.sum()));rng=np.random.default_rng(seed*100003+9719)
 for H in [C,E]:
  count=0
  for i,j in rng.permutation(np.argwhere(M)):
   if count>=target:break
   if rows[i]>1 and cols[j]>2:M[i,j]=False;H[i,j]=True;rows[i]-=1;cols[j]-=1;count+=1
  assert count==target
 assert np.array_equal(M|C|E,O) and not np.any(M&C|M&E|C&E) and not (O.any(1)&~M.any(1)).any() and cols.min()>=2
 S=s.observed_normalize(np.where(M,X,0.),M);mu=np.broadcast_to(S['mu'],X.shape);sd=np.broadcast_to(S['sd'],X.shape);cy=np.zeros_like(X);cy[C]=(X[C]-mu[C])/sd[C];ey=(X[E]-mu[E])/sd[E]
 return S['X_obs'],M,O,C,E,cy,ey,source

class Calibrated(Original):
 def __init__(self,cell,c,cy,**kw):
  super().__init__('I1_mu1_k0.75',**kw);self.cell=cell;self.cal_mask=c.copy();self.cal_y=cy.copy();self.cal_records=[];self.frozen_weight=None
 def _update_dynamic_completion(self,Xt,mask_tensor,epoch,U,V):
  if self.cell=='GI':return super()._update_dynamic_completion(Xt,mask_tensor,epoch,U,V)
  if epoch+1<self.burnin_epochs:return
  if self.cell=='SS' and epoch+1>self.burnin_epochs+1:return
  if epoch+1==self.burnin_epochs and self.cell not in ('SC','FC','SF','SS'):return
  with torch.no_grad():
   self.model_.eval();z,a=self.model_(Xt);z=z.detach().cpu().numpy();a=a.detach().cpu().numpy().astype(float)
   si=self._sample_bandwidths_np(z);sk=self._prototype_bandwidths_np(U,si);D,_=self._adaptive_kernel_np(z,V,si,sk);u=self._update_membership_np(D);W=np.power(np.clip(u,1e-12,1),self.alpha);W/=np.maximum(W.sum(1,keepdims=True),1e-12);p=W@self._decode_numpy(np.asarray(V,dtype=float))
   c=self.cal_mask;y=self.cal_y
   if self.cell=='AE':w=1.;raw=a
   elif self.cell in ('SC','FC','SF','SS'):
    if self.frozen_weight is None:self.frozen_weight=.5 if self.cell=='SF' else coefficients(p,a,y,c);self.static_candidate=np.clip(p+self.frozen_weight*(a-p),-self.completion_clip,self.completion_clip)
    w=self.frozen_weight;raw=p+w*(a-p)
   else:w=coefficients(p,a,y,c,self.cell=='DF');raw=p+w*(a-p)
   candidate=self.static_candidate if self.cell in ('SC','SF','SS') else np.clip(raw,-self.completion_clip,self.completion_clip)
   self.cal_records.append(dict(epoch=epoch+1,weight=np.asarray(w).tolist(),raw_mse=float(np.mean((raw[c]-y[c])**2)),fixed_raw_mse=float(np.mean(((p+.5*(a-p))[c]-y[c])**2)),candidate_mse=float(np.mean((candidate[c]-y[c])**2)),P_mse=float(np.mean((p[c]-y[c])**2)),A_mse=float(np.mean((a[c]-y[c])**2))))
   if epoch+1<=self.burnin_epochs:return
   old=self.completion_;M=self.M_;new=old.copy();new[~M]=candidate[~M] if self.cell=='SS' else ((1-self.completion_eta)*old+self.completion_eta*candidate)[~M];new[M]=self.observed_[M]
   assert np.isfinite(new).all();self.completion_=new;Xt[:,:M.shape[1]].copy_(torch.as_tensor(new,device=Xt.device,dtype=Xt.dtype));self.dynamic_updates_+=1

def fit(job):
 ds,mech,rate,seed,cell=job;row=dict(dataset=ds,mechanism=mech,rate=rate,seed=seed,cell=cell);start=time.perf_counter()
 try:
  X,M,O,C,E,cy,ey,source=setting(ds,mech,rate,seed)
  row.update(source_sha256=source,**{k+'_hash':s.hasharr(v.astype('uint8')) for k,v in [('outer',O),('train',M),('cal',C),('eval',E)]},cal_count=int(C.sum()),eval_count=int(E.sum()),train_count=int(M.sum()),min_train_row=int(M.sum(1).min()),min_train_feature=int(M.sum(0).min()),min_cal_feature=int(C.sum(0).min()),zero_cal_features=int((C.sum(0)==0).sum()))
  import random
  random.seed(seed);np.random.seed(seed);s.set_torch_seed(seed);kw=s.run_one.make_model_kwargs(X.shape[1],seed,100,200);kw.update(alpha=2.5,lambda_cluster=1.)
  base=dict(mask_scale=.25,grad_cap=.5,min_sep_fraction=.25,variance_floor=.5,variance_weight=.1,burnin_epochs=50,completion_eta=.25,completion_clip=5.,**kw)
  model=Original('I1_mu1_k0.75',**base) if cell=='ORIGINAL' else Calibrated(cell,C,cy,**base)
  with warnings.catch_warnings(record=True) as warn:
   warnings.simplefilter('always');pred=model.fit_predict(X,M)
  U=np.asarray(model.membership_);Z=np.asarray(model.latent_);comp=model.completion_;rec=np.asarray(model.X_reconstructed_);V=np.asarray(model.centers_);c1,m1,_=s.concentration(torch.as_tensor(Z));records=np.asarray(model.epoch_records);crec=getattr(model,'cal_records',[])
  preserved=np.array_equal(comp[M],model.observed_[M]);valid_U=bool(np.isfinite(U).all() and U.min()>=0 and U.max()<=1+1e-6 and np.max(abs(U.sum(1)-1))<=1e-6);finite=all(np.isfinite(a).all() for a in [comp,rec,Z,V,records]) and all(torch.isfinite(p).all() for p in model.model_.parameters());valid_w=all(np.isfinite(r['weight']).all() and np.all(np.asarray(r['weight'])>=0) and np.all(np.asarray(r['weight'])<=1) for r in crec)
  row.update(status='success' if finite and preserved and valid_U and valid_w and model.dynamic_updates_==(1 if cell=='SS' else 149) and np.array_equal(M,model.M_) else 'invariant_failure',pretrain_hash=s.hasharr(model.pretrain),C0=model.C0,m0=model.m0,C_final=float(c1),m_final=float(m1),E_C=max(0,float(c1)/model.C0-1),E_m=max(0,float(m1)/model.m0-1),eval_RMSE=float(np.sqrt(np.mean((comp[E]-ey)**2))),eval_MAE=float(np.mean(abs(comp[E]-ey))),cal_RMSE=float(np.sqrt(np.mean((comp[C]-cy[C])**2))),observed_mse=float(np.mean((rec[M]-X[M])**2)),below_floor=float(records[:,14].mean()),min_cluster=int(np.bincount(pred,minlength=2).min()),observed_preserved=bool(preserved),valid_memberships=valid_U,valid_weights=bool(valid_w),dynamic_updates=int(model.dynamic_updates_),membership=U.tolist(),pred=pred.tolist(),decoded_prototypes=model.decoded_prototypes_.tolist(),pretrained=model.pretrain.tolist(),final_latent=Z.tolist(),completed_hash=s.hasharr(comp),eval_estimates=comp[E].tolist(),cal_records=crec,warning_messages=[str(w.message) for w in warn],epoch_records=records.tolist())
 except Exception as e:row.update(status='failed',error=repr(e),traceback=traceback.format_exc())
 row['seconds']=time.perf_counter()-start;return row

def audit(ds):
 import importlib.util
 path=P.parent/'P10G4R5eR2_Reliability'/'run_reliability.py'
 spec=importlib.util.spec_from_file_location('prior_reliability',path);prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
 result=[]
 for old,new in [('ORIGINAL','GI'),('SC','SC')]:
  r=prior.fit((ds,'MAR',.2,99307,old));q=fit((ds,'MAR',.2,99307,new));keys=set(r)-{'cell','seconds'}
  result.append(dict(dataset=ds,comparison=old+'_'+new,exact=r['status']==q['status']=='success' and all(r[k]==q[k] for k in keys),fields=len(keys),different=[k for k in keys if r[k]!=q[k]]))
 return result

def main():
 s.init()
 with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn'),initializer=s.init) as pool:checks=[x for group in pool.map(audit,s.DS) for x in group]
 (P/'wrapper_audit.json').write_text(json.dumps(checks,indent=2));print(checks,flush=True);assert all(r['exact'] for r in checks)
 jobs=[(d,m,r,seed,c) for seed,d,(m,r),c in itertools.product(SEEDS,s.DS,CONDS,CELLS)];payload={}
 for d,m,r,seed,c in jobs:
  if c!='GI':continue
  _,M,O,C,E,*_=setting(d,m,r,seed);tag=f'{d}__{m}__{r}__{seed}'
  for k,v in [('outer',O),('train',M),('cal',C),('eval',E)]:payload[tag+'__'+k]=v.astype('uint8')
 np.savez_compressed(P/'masks.npz',**payload)
 with (P/'fits.jsonl').open('x') as out,ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=s.init) as pool:
  for i,fu in enumerate(as_completed([pool.submit(fit,j) for j in jobs]),1):
   r=fu.result();out.write(json.dumps(r,allow_nan=False)+'\n');out.flush();print(i,len(jobs),r['status'],r.get('error',''),flush=True)
if __name__=='__main__':main()
