"""E4-V2/V3/V4 locked mechanism controls, external labels and hidden truth scored only after fitting."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,argparse,json,hashlib,time,platform,random,traceback
from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd,torch
from threadpoolctl import threadpool_limits
KEY=['dataset','mechanism','rate','seed']; DS=['MTBLS161','MTBLS404','human_cachexia']
SEEDS=[61013,62023,63029,64033,65053,66067,67073,68087,69097,70111]
CELLS={'RC1':('ocs','variance',1.,2.5),'RC2':('ae','variance',1.,2.5),'RC3':('pg','variance',1.,2.5),'RC4':('static','variance',1.,2.5),'RG0':('half','none',1.,2.5),'RG1':('half','original',1.,2.5),'RG2':('half','projection',1.,2.5),'RG3':('half','relaxed',1.,2.5),'RA2':('half','variance',1.,2.),'R11':('half','variance',1.,2.5),'R01':('off','variance',1.,2.5),'F00':('pg','original',1.,2.)}
LIMIT=None
def init(root):
 global LIMIT
 sys.path.insert(0,str(Path(root)/'src'));torch.set_num_threads(1);LIMIT=threadpool_limits(limits=1)
def mask_subset(M,seed,fraction=.1):
 rng=np.random.default_rng(seed);H=np.zeros_like(M,dtype=bool)
 for j in range(M.shape[1]):
  idx=np.flatnonzero(M[:,j]);n=min(len(idx)-2,max(1,int(round(fraction*len(idx)))))
  if n>0:H[rng.choice(idx,n,replace=False),j]=True
 return H

def fit(job):
 from run_one import ROOT,make_model_kwargs,generate_missingness,observed_normalize
 from pg_jmadkfc import PGJMADKFC
 from JMADKFC_diagnostic_worker import set_torch_seed,external_clustering_metrics
 ds,mech,rate,seed,cell=job;row=dict(zip(KEY+['cell'],job));start=time.perf_counter();comp,guard,lam,alpha=CELLS[cell];cfg={'omega':.5}
 class Variant(PGJMADKFC):
  def __init__(self,**kw):self.omegas=[];self.gstats=[];self.orth_stats=[];self.var_stats=[];self.static_candidate=None;self.epoch_diag=[];self.snapshots={};super().__init__(**kw)
  def _optimizer_step_diagnostic(self,optimizer,rec_loss,akf_loss,reg_loss,lam,Z,U,V,sigma_i,epoch):
   with torch.no_grad():
    sd=torch.sqrt(torch.var(Z,dim=0,unbiased=False)+1e-8);floor_d=self.variance_floor*torch.as_tensor(self.std_ref_,device=Z.device,dtype=Z.dtype);self.epoch_diag.append(float((sd<floor_d).float().mean()))
   if guard not in ('cone','variance','projection'):return super()._optimizer_step_diagnostic(optimizer,rec_loss,akf_loss,reg_loss,lam,Z,U,V,sigma_i,epoch)
   enc=list(self.model_.encoder.parameters());dec=list(self.model_.decoder.parameters())
   std=torch.sqrt(torch.var(Z,dim=0,unbiased=False)+1e-8);ref=torch.as_tensor(self.std_ref_,device=Z.device,dtype=Z.dtype);floor=self.variance_floor*ref;var_loss=torch.mean(torch.relu(floor-std)**2)
   r=self._flat(torch.autograd.grad(rec_loss,enc,retain_graph=True,allow_unused=True),enc);g=lam*self._flat(torch.autograd.grad(akf_loss+self.variance_weight*var_loss,enc,retain_graph=True,allow_unused=True),enc)
   q=r+g;rr=torch.dot(r,r);gg=torch.dot(g,g);rq=torch.dot(r,q);gq=torch.dot(g,q)
   if guard in ('variance','projection'):
    dot=torch.dot(r,g);gp=g-torch.minimum(dot,torch.zeros_like(dot))/(rr+1e-12)*r;s=1.
    if guard=='variance':
     h=self._flat(torch.autograd.grad(var_loss,enc,retain_graph=True,allow_unused=True),enc);A=float(torch.dot(h,r));B=float(torch.dot(h,gp))
     if B<0:s=float(np.clip(A/(-B),0,1)) if A>=0 else 0.
     # B>=0: full clustering contribution maximizes feasibility; if both constraints cannot be met, minimize linearized variance increase.
     self.var_stats.append([s,A+s*B,float(A+s*B>=-1e-10)])
    d=r+s*gp;active=int(dot.item()<0)
   elif rq.item()<0 and rr.item()>0:d=q-rq/rr*r;active=1
   elif gq.item()<0 and gg.item()>0:d=q-gq/gg*g;active=2
   else:d=q;active=0
   self.gstats.append([active,float(torch.linalg.vector_norm(d)/(torch.linalg.vector_norm(q)+1e-12)),float(torch.dot(r,d)/(rr+1e-12)),float(torch.dot(g,d)/(gg+1e-12)),float((std<floor).float().mean())])
   greg=self._flat(torch.autograd.grad(reg_loss,enc,retain_graph=True,allow_unused=True),enc);gdec=torch.autograd.grad(rec_loss+self.beta_reg*reg_loss,dec,allow_unused=True);d=d+self.beta_reg*greg
   offset=0
   for p in enc:
    m=p.numel();p.grad=d[offset:offset+m].reshape_as(p).detach().clone();offset+=m
   for p,h in zip(dec,gdec):p.grad=(torch.zeros_like(p) if h is None else h).detach().clone()
   optimizer.step()
  def _update_dynamic_completion(self,Xt,mask_tensor,epoch,U,V):
   if comp=='off':return
   if comp=='pg':return super()._update_dynamic_completion(Xt,mask_tensor,epoch,U,V)
   if epoch+1<=self.burnin_epochs and not (comp=='static' and epoch+1==50):return
   with torch.no_grad():
    self.model_.eval();M=self.M_;d=M.shape[1]
    if comp=='ae':
     # Exact decoder-only path from E2 C2, avoid p + (a-p) floating-point cancellation and extra computations.
     _,rec=self.model_(Xt);candidate=np.clip(rec.detach().cpu().numpy().astype(float),-self.completion_clip,self.completion_clip);old=self.completion_;new=old.copy();new[~M]=((1-self.completion_eta)*old+self.completion_eta*candidate)[~M];new[M]=self.observed_[M];self.omegas.append(1.)
     if not np.isfinite(new).all():raise FloatingPointError('nonfinite completion')
     self.completion_=new;Xt[:,:d].copy_(torch.as_tensor(new,device=Xt.device,dtype=Xt.dtype));self.dynamic_updates_+=1;return
    P=self._decode_numpy(np.asarray(V,dtype=float))
    def estimates(T):
     z,a=self.model_(T);z=z.detach().cpu().numpy();a=a.detach().cpu().numpy().astype(float);si=self._sample_bandwidths_np(z);sk=self._prototype_bandwidths_np(U,si);D,_=self._adaptive_kernel_np(z,V,si,sk);u=self._update_membership_np(D);W=np.power(np.clip(u,1e-12,1),self.alpha);W/=np.maximum(W.sum(axis=1,keepdims=True),1e-12);return W@P,a
    p,a=estimates(Xt)
    if comp=='ocs':
     z,_=self.model_(Xt);z=z.detach().cpu().numpy();si=self._sample_bandwidths_np(z);sk=self._prototype_bandwidths_np(U,si);D,_=self._adaptive_kernel_np(z,V,si,sk);u=self._update_membership_np(D);W=np.power(np.clip(u,1e-12,1),self.alpha);den=W.T@M.astype(float);num=W.T@self.observed_;Pobs=np.divide(num,den,out=np.zeros_like(num),where=den>1e-12);candidate=np.clip((W/np.maximum(W.sum(1,keepdims=True),1e-12))@Pobs,-self.completion_clip,self.completion_clip)
    elif comp=='static':
     if epoch+1==50:
      self.static_candidate=np.clip(p+.5*(a-p),-self.completion_clip,self.completion_clip);return
     candidate=self.static_candidate
    elif comp=='cal':
     H=mask_subset(M,seed*100003+epoch+173,.1);m=M&~H;tmp=Xt.clone();tmp[:,:d][torch.as_tensor(H,device=Xt.device)]=0;mf=m.astype(np.float32);tmp[:,d:].copy_(torch.as_tensor(self.mask_scale*(mf-mf.mean(0,keepdims=True)),dtype=Xt.dtype,device=Xt.device));pc,ac=estimates(tmp);v=(ac-pc)[H];e=(self.observed_-pc)[H];den=float(v@v);omega=float(np.clip((v@e)/den,0,1)) if den>1e-12 else .5
    elif comp=='orth':
     # Constrained projection of AE prediction onto clipped prototype-score hyperplane, per missing subvector.
     C=self.completion_clip;v=np.where(~M,P[1]-P[0],0.);norm=np.linalg.norm(v,axis=1,keepdims=True);valid=norm[:,0]>1e-10;v=np.divide(v,norm,out=np.zeros_like(v),where=norm>1e-10);pclip=np.clip(p,-C,C);target=np.sum(v*pclip,axis=1)
     def f(l):return np.sum(v*np.clip(a-l[:,None]*v,-C,C),axis=1)-target
     lo=-np.ones(len(a));hi=np.ones(len(a))
     for _ in range(50):
      left=f(lo)<0;right=f(hi)>0
      if not np.any(left|right):break
      lo[left]*=2;hi[right]*=2
     for _ in range(48):
      mid=(lo+hi)/2;left=f(mid)>0;lo=np.where(left,mid,lo);hi=np.where(left,hi,mid)
     candidate=np.clip(a-((lo+hi)/2)[:,None]*v,-C,C);viol=float(np.max(np.abs(np.sum(v*candidate,axis=1)-target)));self.orth_stats.append([float(valid.mean()),viol,float(np.sqrt(np.mean((candidate[~M]-np.clip(a,-C,C)[~M])**2)))])
     if viol>1e-6:raise ArithmeticError(f'prototype constraint violation {viol}')
    else:omega=float(cfg.get('omega',.5)) if comp=='half' else 1.
    if comp not in ('orth','ocs','static'):
     self.omegas.append(omega);candidate=np.clip(p+omega*(a-p),-self.completion_clip,self.completion_clip)
    old=self.completion_;new=old.copy();new[~M]=((1-self.completion_eta)*old+self.completion_eta*candidate)[~M];new[M]=self.observed_[M]
    if not np.isfinite(new).all():raise FloatingPointError('nonfinite completion')
    self.completion_=new;Xt[:,:d].copy_(torch.as_tensor(new,device=Xt.device,dtype=Xt.dtype));self.dynamic_updates_+=1
 try:
  path=ROOT/'data'/(ds+'_prepared.npz')
  with np.load(path,allow_pickle=False) as data:Xlog=np.asarray(data['X_log'],float);source=str(data['source_sha256'])
  _,M=generate_missingness(Xlog,mech,rate,random_state=int(seed),gamma=3.0);M=np.asarray(M,dtype=bool);S=observed_normalize(Xlog,M);X=S['X_obs']
  random.seed(seed);np.random.seed(seed);set_torch_seed(seed);kw=make_model_kwargs(X.shape[1],seed,100,200);kw.update(alpha=alpha,lambda_cluster=lam)
  model=Variant(mask_scale=.25,grad_cap=(2. if guard=='relaxed' else .5),min_sep_fraction=.25,variance_floor=.5,variance_weight=.1,burnin_epochs=(199 if comp=='off' else 50),completion_eta=.25,completion_clip=5.,**kw)
  if guard=='none':model.mode='no_guard'
  pred=model.fit_predict(X,M);U=np.asarray(model.membership_,float);C=model.completion_;rec=np.asarray(model.X_reconstructed_);Z=np.asarray(model.latent_);V=np.asarray(model.centers_)
  good=all(np.isfinite(a).all() for a in [U,C,rec,Z,V]) and all(torch.isfinite(p).all().item() for p in model.model_.parameters()) and np.array_equal(C[M],model.observed_[M]) and np.array_equal(model.M_,M) and np.max(np.abs(U.sum(1)-1))<=1e-6 and U.min()>=0 and U.max()<=1+1e-6 and model.dynamic_updates_==(0 if comp=='off' else 149) and model.separation_+1e-6>=max(model.min_sep_fraction*model._initial_proto_separation,1e-6)
  with np.load(path,allow_pickle=False) as data:y=np.asarray(data['y'],np.int64)
  scores=external_clustering_metrics(y,pred);T=S['X_truth_scaled'];err=C[~M]-T[~M];vs=[];vt=[]
  for j in range(M.shape[1]):
   h=~M[:,j]
   if h.sum()>=2:vs.append(np.var(C[h,j]));vt.append(np.var(T[h,j]))
  sizes=np.bincount(pred,minlength=2)
  row.update(status='success' if good else 'invariant_failure',source_sha256=source,mask_sha256=hashlib.sha256(M.astype(np.uint8).tobytes()).hexdigest(),**{k:float(scores[k]) for k in ('ARI','NMI','ACC')},RMSE=float(np.sqrt(np.mean(err**2))),MAE=float(np.mean(np.abs(err))),observed_mse=float(np.mean((rec[M]-X[M])**2)),entropy=float(np.mean(-np.sum(U*np.log(np.clip(U,1e-12,1)),axis=1))/np.log(2)),hidden_variance_ratio=float(sum(vs)/max(sum(vt),1e-12)),min_cluster=int(sizes.min()),prototype_separation=float(model.separation_),prototype_projection_count=int(model.projection_count_),dynamic_updates=int(model.dynamic_updates_),membership=U.tolist(),pred=pred.tolist(),decoded_prototypes=model._decode_numpy(V).tolist(),seconds=time.perf_counter()-start)
  if model.var_stats:
   D=np.asarray(model.var_stats);row.update(variance_scale_mean=float(D[:,0].mean()),variance_scale_active=float(np.mean(D[:,0]<1)),variance_nonincrease_fraction=float(D[:,2].mean()))
  row['latent_below_floor_fraction']=float(np.mean(model.epoch_diag))
 except Exception as e:row.update(status='failed',error=repr(e),traceback=traceback.format_exc())
 return row

def main():
 p=argparse.ArgumentParser();p.add_argument('--frozen',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,default=SEEDS);p.add_argument('--cells',nargs='+',choices=CELLS,default=['RC1','RC2','RC3','RC4','RG0','RG1','RG2','RG3','RA2']);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);init(a.frozen)
 jobs=[(d,m,r,s,c) for s,d,m,r,c in product(a.seeds,DS,['MAR','MNAR'],[.1,.2,.3],a.cells)];rows=[]
 (a.out/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,workers=a.workers,seeds=a.seeds,cells={c:CELLS[c] for c in a.cells}),indent=2))
 checkpoint=a.out/'fits.jsonl'
 if checkpoint.exists():
  rows=[json.loads(x) for x in checkpoint.read_text().splitlines() if x.strip()];done={tuple(r[k] for k in KEY+['cell']) for r in rows};assert len(done)==len(rows) and done.issubset(set(jobs))
 else:done=set()
 with checkpoint.open('a') as log,ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.frozen),)) as pool:
  for f in as_completed([pool.submit(fit,j) for j in jobs if j not in done]):
   r=f.result();rows.append(r);log.write(json.dumps(r,allow_nan=False)+'\n');log.flush()
   if len(rows)%20==0 or r['status']!='success':print('Progress',len(rows),'/',len(jobs),r['status'],r.get('error',''),flush=True)
 pd.DataFrame([{k:v for k,v in r.items() if k not in ('membership','pred','decoded_prototypes')} for r in rows]).sort_values(KEY+['cell']).to_csv(a.out/'fits.csv',index=False)
if __name__=='__main__':main()
