"""FR implementation candidate; observed-only API. No development labels or hidden truth."""
from pathlib import Path
import sys,random
import numpy as np,torch
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'P10G4R5c_Factorial'))
import run_screen as s
from calibration_pool import pooled_weight


def make_folds(O,seed):
    O=np.asarray(O,bool); available=O.copy(); folds=[]
    if O.ndim!=2 or O.sum(1).min()<1 or O.sum(0).min()<2: raise ValueError('invalid outer mask')
    target=round(.1*int(O.sum())); rng=np.random.default_rng(seed*100003+13721)
    if target<1: raise ValueError('empty calibration fold')
    for _ in range(2):
        H=np.zeros_like(O); rows=O.sum(1); cols=O.sum(0); count=0
        for i,j in rng.permutation(np.argwhere(available)):
            if count>=target:break
            if rows[i]>1 and cols[j]>2:
                H[i,j]=True; rows[i]-=1; cols[j]-=1; count+=1
        if count!=target:raise ValueError('calibration fold impossible')
        available &= ~H; folds.append(H)
    assert not np.any(folds[0]&folds[1])
    return folds


def params(dim,seed,alpha,lam,joint):
    random.seed(seed);np.random.seed(seed);s.set_torch_seed(seed)
    kw=s.run_one.make_model_kwargs(dim,seed,100,joint);kw.update(alpha=alpha,lambda_cluster=lam)
    return dict(mask_scale=.25,grad_cap=.5,min_sep_fraction=.25,variance_floor=.5,variance_weight=.1,burnin_epochs=50,completion_eta=.25,completion_clip=5.,**kw)


def raw_target(model,Xt,U,V):
    # Exact arithmetic/order copied from the archived Calibrated SC implementation.
    with torch.no_grad():
        model.model_.eval();z,a=model.model_(Xt);z=z.detach().cpu().numpy();a=a.detach().cpu().numpy().astype(float)
        si=model._sample_bandwidths_np(z);sk=model._prototype_bandwidths_np(U,si);D,_=model._adaptive_kernel_np(z,V,si,sk);u=model._update_membership_np(D);W=np.power(np.clip(u,1e-12,1),model.alpha);W/=np.maximum(W.sum(1,keepdims=True),1e-12);p=W@model._decode_numpy(np.asarray(V,dtype=float))
    return p,a

class Pilot(s.Controlled):
    def __init__(self,**kw):
        super().__init__('I1_mu1_k0.75',**kw);self.snapshot=None
    def _optimizer_step_diagnostic(self,optimizer,rec_loss,akf_loss,reg_loss,lam,Z,U,V,sigma_i,epoch):
        super()._optimizer_step_diagnostic(optimizer,rec_loss,akf_loss,reg_loss,lam,Z,U,V,sigma_i,epoch)
        # The frozen base fit suppresses the completion callback in the last epoch.
        # Capture immediately after the epoch-50 optimizer step, with that epoch's U,V.
        if epoch==49:self.snapshot=raw_target(self,self.audit_Xt,U,V)

class FullRefit(s.Controlled):
    def __init__(self,omega,**kw):
        if not np.isfinite(omega) or not 0<=omega<=1:raise ValueError('invalid omega')
        super().__init__('I1_mu1_k0.75',**kw);self.omega=float(omega);self.static_candidate=None;self.snapshot=None
    def _update_dynamic_completion(self,Xt,mask_tensor,epoch,U,V):
        if epoch+1<self.burnin_epochs:return
        with torch.no_grad():
            if epoch+1==self.burnin_epochs:
                self.snapshot=raw_target(self,Xt,U,V);p,a=self.snapshot
                self.static_candidate=np.clip(p+self.omega*(a-p),-self.completion_clip,self.completion_clip);return
            if self.static_candidate is None:raise RuntimeError('missing epoch-50 target')
            M=self.M_;old=self.completion_;new=old.copy();new[~M]=((1-self.completion_eta)*old+self.completion_eta*self.static_candidate)[~M];new[M]=self.observed_[M]
            if not np.isfinite(new).all():raise FloatingPointError('nonfinite completion')
            self.completion_=new;Xt[:,:M.shape[1]].copy_(torch.as_tensor(new,device=Xt.device,dtype=Xt.dtype));self.dynamic_updates_+=1


def fit_fr(Xobs,O,seed,alpha,lam):
    """Fit using outer-observed entries only. Return fitted model, scale and audit metadata."""
    import time
    start=time.perf_counter();Xobs=np.asarray(Xobs,float);O=np.asarray(O,bool)
    if Xobs.shape!=O.shape or not np.isfinite(Xobs[O]).all():raise ValueError('invalid input')
    Xsafe=np.where(O,Xobs,0.);folds=make_folds(O,seed);pool=[];audit=[]
    for H,ps in zip(folds,(seed+101,seed+211)):
        M=O&~H; S=s.observed_normalize(np.where(M,Xsafe,0.),M)
        m=Pilot(**params(Xsafe.shape[1],ps,alpha,lam,50));m.fit(S['X_obs'],M)
        assert len(m.epoch_records)==50 and m.dynamic_updates_==0 and m.snapshot is not None
        p,a=m.snapshot;y=((Xsafe-S['mu'])/S['sd'])[H];pool.append((p[H],a[H],y))
        audit.append(dict(seed=ps,train_hash=s.hasharr(M.astype('uint8')),cal_hash=s.hasharr(H.astype('uint8')),cal_count=int(H.sum()),snapshot_p_hash=s.hasharr(p),snapshot_a_hash=s.hasharr(a),updates=m.dynamic_updates_,joint_epochs=len(m.epoch_records)))
    w=pooled_weight(pool);S=s.observed_normalize(Xsafe,O);m=FullRefit(w,**params(Xsafe.shape[1],seed,alpha,lam,200));m.fit(S['X_obs'],O)
    assert len(m.epoch_records)==200 and m.dynamic_updates_==149 and np.array_equal(m.completion_[O],m.observed_[O])
    U=np.asarray(m.membership_); arrays=[U,m.completion_,m.latent_,m.centers_,m.X_reconstructed_,m.epoch_records]
    assert all(np.isfinite(a).all() for a in arrays) and all(torch.isfinite(p).all() for p in m.model_.parameters())
    assert U.min()>=0 and U.max()<=1+1e-6 and np.max(abs(U.sum(1)-1))<=1e-6
    # Candidate degeneracy is a reported failure of the selection gate, not silently dropped.
    return m,S,dict(omega=w,pilots=audit,outer_hash=s.hasharr(O.astype('uint8')),updates=m.dynamic_updates_,min_cluster=int(np.bincount(m.labels_,minlength=2).min()),elapsed_seconds=time.perf_counter()-start)
