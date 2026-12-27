import os,sys,json,hashlib,random,time,traceback,itertools,multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
P=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('PG_FROZEN',P.parent/'P10G4R1_Reproducibility'/'frozen'))
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch
from threadpoolctl import threadpool_limits
import run_one,run_e7
from JMADKFC_diagnostic_worker import set_torch_seed,observed_normalize
from reference_variant import Variant
from influence_math import concentration,cap_loss,choose_scale
DS=['MTBLS161','MTBLS404','human_cachexia']; CONDS=[('MAR',.2),('MNAR',.2),('CORRELATED',.4)]; SEEDS=[92003,93001]
CELLS={'R11':(0,0.,1.)}|{f'I{i}_mu{mu:g}_k{k:g}':(i,mu,k) for i,mu,k in itertools.product([1,2,3],[.1,1.],[.75,1.])}
LIMIT=None

def init():
 global LIMIT
 torch.set_num_threads(1)
 if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
 torch.use_deterministic_algorithms(True);LIMIT=threadpool_limits(limits=1)
 assert torch.backends.cpu.get_cpu_capability()=='AVX2' and torch.are_deterministic_algorithms_enabled()

def hasharr(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def setting(ds,mech,rate,seed):
 with np.load(ROOT/'data'/f'{ds}_prepared.npz',allow_pickle=False) as f: X=np.asarray(f['X_log'],float);source=str(f['source_sha256'])
 gen=run_e7.generate if mech=='CORRELATED' else run_one.generate_missingness
 O=np.asarray(gen(X,mech,rate,random_state=seed,gamma=3.)[1],bool)
 X=np.where(O,X,0.);M=O.copy();H=np.zeros_like(O);rows=M.sum(1);cols=M.sum(0);target=round(.1*int(O.sum()));rng=np.random.default_rng(seed*100003+7919)
 for i,j in rng.permutation(np.argwhere(O)):
  if H.sum()>=target:break
  if rows[i]>1 and cols[j]>2:M[i,j]=False;H[i,j]=True;rows[i]-=1;cols[j]-=1
 assert H.sum()==target and target>0 and np.all(H<=O) and np.array_equal(M|H,O) and not (O.any(1)&~M.any(1)).any() and cols.min()>=2
 S=observed_normalize(np.where(M,X,0.),M);truth=(X[H]-np.broadcast_to(S['mu'],X.shape)[H])/np.broadcast_to(S['sd'],X.shape)[H]
 return S['X_obs'],M,O,H,truth,source

class Controlled(Variant):
 def __init__(self,cell,**kw):
  super().__init__(**kw);self.kind,self.mu,self.kappa=CELLS[cell];self.epoch_records=[];self.C0=None;self.pretrain=None
 def _pretrain_autoencoder(self,*args,**kw):
  self.audit_Xt=args[0];return super()._pretrain_autoencoder(*args,**kw)
 def _optimizer_step_diagnostic(self,optimizer,rec_loss,akf_loss,reg_loss,lam,Z,U,V,sigma_i,epoch):
  C,m,_=concentration(Z)
  if self.C0 is None:self.C0=float(C.detach());self.m0=float(m.detach());self.pretrain=Z.detach().cpu().numpy().copy()
  iloss,C,m,cap=cap_loss(Z,self.C0,self.kappa)
  enc=list(self.model_.encoder.parameters());dec=list(self.model_.decoder.parameters())
  std=torch.sqrt(torch.var(Z,dim=0,unbiased=False)+1e-8);floor=self.variance_floor*torch.as_tensor(self.std_ref_,device=Z.device,dtype=Z.dtype);v=torch.mean(torch.relu(floor-std)**2)
  r=self._flat(torch.autograd.grad(rec_loss,enc,retain_graph=True,allow_unused=True),enc)
  hV=self._flat(torch.autograd.grad(v,enc,retain_graph=True,allow_unused=True),enc)
  hI=self._flat(torch.autograd.grad(iloss,enc,retain_graph=True,allow_unused=True),enc)
  g=lam*self._flat(torch.autograd.grad(akf_loss+self.variance_weight*v+(self.mu*iloss if self.kind else 0.),enc,retain_graph=True,allow_unused=True),enc)
  rr=torch.dot(r,r);dot=torch.dot(r,g);gp=g-torch.minimum(dot,torch.zeros_like(dot))/(rr+1e-12)*r
  def ab(h):return float(torch.dot(h,r)),float(torch.dot(h,gp))
  av,bv=ab(hV);ai,bi=ab(hI)
  if self.kind in (0,1):s=1. if bv>=0 else float(np.clip(av/(-bv),0,1)) if av>=0 else 0.
  elif self.kind==2:s=choose_scale([ab(self.variance_weight*hV+self.mu*hI)])
  else:s=choose_scale([(av,bv),(ai,bi)])
  if self.kind==0:
   super()._optimizer_step_diagnostic(optimizer,rec_loss,akf_loss,reg_loss,lam,Z,U,V,sigma_i,epoch)
   assert s==self.var_stats[-1][0]
  else:
   self.epoch_diag.append(float((std<floor).float().mean()));d=r+s*gp
   greg=self._flat(torch.autograd.grad(reg_loss,enc,retain_graph=True,allow_unused=True),enc);gdec=torch.autograd.grad(rec_loss+self.beta_reg*reg_loss,dec,allow_unused=True);d=d+self.beta_reg*greg
   offset=0
   for p in enc:
    size=p.numel();p.grad=d[offset:offset+size].reshape_as(p).detach().clone();offset+=size
   for p,h in zip(dec,gdec):p.grad=(torch.zeros_like(p) if h is None else h).detach().clone()
   if not all(torch.isfinite(p.grad).all() for p in enc+dec):raise FloatingPointError('nonfinite gradient')
   optimizer.step()
  with torch.no_grad():
   z1,_=self.model_(self.audit_Xt);i1,c1,m1,_=cap_loss(z1,self.C0,self.kappa);v1=torch.mean(torch.relu(floor-torch.sqrt(torch.var(z1,dim=0,unbiased=False)+1e-8))**2)
   self.epoch_records.append([epoch+1,float(C.detach()),float(m.detach()),s,av,bv,ai,bi,float(v.detach()),float(iloss.detach()),float(c1),float(m1),float(v1),float(i1),float((std<floor).float().mean())])

def build(cls,cell,dim,seed):
 random.seed(seed);np.random.seed(seed);set_torch_seed(seed)
 kw=run_one.make_model_kwargs(dim,seed,100,200);kw.update(alpha=2.5,lambda_cluster=1.)
 base=dict(mask_scale=.25,grad_cap=.5,min_sep_fraction=.25,variance_floor=.5,variance_weight=.1,burnin_epochs=50,completion_eta=.25,completion_clip=5.,**kw)
 return cls(cell,**base) if cls is Controlled else cls(**base)

def fit(job):
 ds,mech,rate,seed,cell=job; row=dict(dataset=ds,mechanism=mech,rate=rate,seed=seed,cell=cell);start=time.perf_counter()
 try:
  import warnings
  X,M,O,H,truth,source=setting(ds,mech,rate,seed)
  row.update(source_sha256=source,outer_mask_hash=hasharr(O.astype('uint8')),mask_hash=hasharr(M.astype('uint8')),holdout_hash=hasharr(H.astype('uint8')),holdout_count=int(H.sum()),outer_observed=int(O.sum()),outer_empty_rows=int((~O.any(1)).sum()),min_observed_feature=int(M.sum(0).min()),min_observed_sample=int(M.sum(1).min()))
  model=build(Controlled,cell,X.shape[1],seed)
  with warnings.catch_warnings(record=True) as warn:
   warnings.simplefilter('always');pred=model.fit_predict(X,M)
  U=np.asarray(model.membership_);Z=np.asarray(model.latent_);C=model.completion_;rec=np.asarray(model.X_reconstructed_);V=np.asarray(model.centers_)
  c1,m1,_=concentration(torch.as_tensor(Z));records=np.asarray(model.epoch_records)
  preserved=np.array_equal(C[M],model.observed_[M]);mask_ok=np.array_equal(M,model.M_);valid_U=np.isfinite(U).all() and U.min()>=0 and U.max()<=1+1e-6 and np.max(np.abs(U.sum(1)-1))<=1e-6
  finite=all(np.isfinite(a).all() for a in [C,rec,Z,V,records]) and all(torch.isfinite(p).all() for p in model.model_.parameters());sep=model.separation_+1e-6>=max(model.min_sep_fraction*model._initial_proto_separation,1e-6)
  row.update(status='success' if finite and preserved and mask_ok and valid_U and sep and model.dynamic_updates_==149 else 'invariant_failure',pretrain_hash=hasharr(model.pretrain),C0=model.C0,m0=model.m0,C_final=float(c1),m_final=float(m1),E_C=max(0,float(c1)/model.C0-1),E_m=max(0,float(m1)/model.m0-1),holdout_RMSE=float(np.sqrt(np.mean((C[H]-truth)**2))),observed_mse=float(np.mean((rec[M]-X[M])**2)),below_floor=float(records[:,14].mean()),min_cluster=int(np.bincount(pred,minlength=2).min()),observed_preserved=bool(preserved),mask_ok=bool(mask_ok),valid_memberships=bool(valid_U),dynamic_updates=int(model.dynamic_updates_),mean_scale=float(records[:,3].mean()),variance_criterion=float(np.mean(records[:,4]+records[:,3]*records[:,5]>=-1e-10)),influence_criterion=float(np.mean(records[:,6]+records[:,3]*records[:,7]>=-1e-10)),actual_variance_nonincrease=float(np.mean(records[:,12]-records[:,8]<=1e-10)),actual_influence_nonincrease=float(np.mean(records[:,13]-records[:,9]<=1e-10)),membership=U.tolist(),pred=pred.tolist(),decoded_prototypes=model.decoded_prototypes_.tolist(),pretrained=model.pretrain.tolist(),final_latent=Z.tolist(),completed_hash=hasharr(C),warning_messages=[str(w.message) for w in warn],epoch_records=records.tolist())
 except Exception as e:row.update(status='failed',error=repr(e),traceback=traceback.format_exc())
 row['seconds']=time.perf_counter()-start;return row

def audit(ds):
 seed=SEEDS[0];X,M,*_=setting(ds,'MAR',.2,seed);orig=build(Variant,'R11',X.shape[1],seed);orig.fit(X,M);new=build(Controlled,'R11',X.shape[1],seed);new.fit(X,M)
 a={k:bool(np.array_equal(getattr(orig,k),getattr(new,k))) for k in ['membership_','labels_','latent_','centers_','completion_','X_reconstructed_','decoded_prototypes_','std_ref_','joint_loss_history_']};return dict(dataset=ds,**a,pass_all=all(a.values()))

def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['audit','screen'],required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();init()
 if a.phase=='audit':
  with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn'),initializer=init) as pool:rows=list(pool.map(audit,DS))
  (P/'reference_audit.json').write_text(json.dumps(rows,indent=2));print(rows,flush=True);assert all(r['pass_all'] for r in rows);return
 assert all(r['pass_all'] for r in json.loads((P/'reference_audit.json').read_text()))
 jobs=[(d,m,r,s,c) for s,d,(m,r),c in itertools.product(SEEDS,DS,CONDS,CELLS)];path=P/'fits.jsonl';assert not path.exists()
 with path.open('w') as f,ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('spawn'),initializer=init) as pool:
  for i,fu in enumerate(as_completed([pool.submit(fit,j) for j in jobs]),1):
   row=fu.result();f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
   if i%10==0 or row['status']!='success':print(i,'/',len(jobs),row['status'],row.get('error',''),flush=True)
 print('DONE',flush=True)
if __name__=='__main__':main()
