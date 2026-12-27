from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from fr_core import s,make_folds,params,Pilot,FullRefit,raw_target,fit_fr
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'P10G4R5eR3_Confirmation'))
import run_reliability as r
sys.path.insert(0,str(P.parent/'P10G4R5eR4a_Operational'))
import run_operational as op
s.init()
# Reference replay on a prespecified historical condition, not a new screening condition.
key=['MTBLS161','MAR',.2,80101]
checks=[]
for name,archive,fun,cell in [('GI-full','GI_full.jsonl',op.f.fit,'F11'),('SC','fits.jsonl',op.fit,'SC')]:
    old=next(x for x in map(json.loads,(P.parent/'P10G4R5eR4a_Operational'/archive).open()) if [x[k] for k in op.KEY]==key and x['cell']==('GI_full' if name=='GI-full' else 'SC'))
    new=fun((*key,cell));diff=[k for k in old if k not in ('cell','seconds') and old[k]!=new.get(k)];checks.append(dict(reference=name,condition=key,fields=len(old)-2,differences=diff,status=new.get('status'),exact=not diff and new.get('status')=='success'));print(checks[-1],flush=True)
# Synthetic-only new FR path; no development outcome used.
rng=np.random.default_rng(72021);X=rng.normal(size=(40,12));X[20:,:4]+=2.;O=rng.random(X.shape)>.2;H=make_folds(O,72021)[0];M=O&~H;S=s.observed_normalize(np.where(M,X,0.),M);cy=np.where(H,(X-S['mu'])/S['sd'],0.)
class CaptureSC(r.Calibrated):
    def _update_dynamic_completion(self,Xt,mask_tensor,epoch,U,V):
        if epoch==49:self.snapshot=raw_target(self,Xt,U,V)
        return super()._update_dynamic_completion(Xt,mask_tensor,epoch,U,V)
a=Pilot(**params(12,72021,2.5,1.,50));a.fit(S['X_obs'],M)
b=CaptureSC('SC',H,cy,**params(12,72021,2.5,1.,200));b.fit(S['X_obs'],M)
exact=[bool(np.array_equal(i,j)) for i,j in zip(a.snapshot,b.snapshot)]
expected=np.clip(b.snapshot[0]+b.frozen_weight*(b.snapshot[1]-b.snapshot[0]),-5,5)
assert all(exact) and np.array_equal(expected,b.static_candidate)
# Same full-observation model with fixed coefficient vs original SC on same input.
c=FullRefit(b.frozen_weight,**params(12,72021,2.5,1.,200));c.fit(S['X_obs'],M)
match={k:bool(np.array_equal(getattr(b,k),getattr(c,k))) for k in ['membership_','labels_','latent_','centers_','completion_','X_reconstructed_','static_candidate','epoch_records']};assert all(match.values())
m,S,meta=fit_fr(np.where(O,X,np.nan),O,72021,2.5,1.);n,T,meta2=fit_fr(np.where(O,X,123456.),O,72021,2.5,1.)
# Hidden values altered drastically; fitting and all outputs must be identical.
leak={k:bool(np.array_equal(getattr(m,k),getattr(n,k))) for k in ['membership_','labels_','latent_','centers_','completion_','X_reconstructed_','static_candidate','epoch_records']};assert all(leak.values()) and meta['omega']==meta2['omega']
report=dict(reference_replays=checks,epoch50_exact_p_a=exact,fixed_weight_equivalence=match,hidden_value_invariance=leak,synthetic_FR=meta,synthetic_FR_second=meta2,synthetic_model_fits=9,historical_reference_fits=2,development_screening_fits=0,untouched_evaluation_fits=0)
(P/'preflight_results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
assert all(x['exact'] for x in checks)
