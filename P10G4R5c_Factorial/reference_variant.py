import numpy as np, torch
from pg_jmadkfc import PGJMADKFC
comp="half"
guard="variance"
cfg={"omega":.5}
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
