"""Pooled observed-only calibration primitive; no model training or label access."""
import numpy as np

def pooled_weight(folds, eps=1e-12):
    numerator=denominator=0.
    for p,a,y in folds:
        p,a,y=(np.asarray(t,dtype=np.float64) for t in (p,a,y))
        if p.shape!=a.shape or p.shape!=y.shape or not all(np.isfinite(t).all() for t in (p,a,y)):
            raise ValueError('Mismatched or nonfinite calibration arrays')
        v=a-p; e=y-p
        numerator+=float(np.sum(v*e));denominator+=float(np.sum(v*v))
    return float(np.clip(numerator/denominator,0,1)) if denominator>eps else .5

if __name__=='__main__':
    import json
    from pathlib import Path
    rng=np.random.default_rng(20261213);g=np.linspace(0,1,1001);max_excess=-np.inf;ends=[0,0];err=0.
    for _ in range(1000):
        folds=[tuple(rng.normal(size=n) for _ in range(3)) for n in [int(rng.integers(1,50)),int(rng.integers(1,50))]]
        w=pooled_weight(folds);p,a,y=map(np.concatenate,zip(*folds));v=a-p;e=y-p
        pooled=np.clip(np.dot(v,e)/np.dot(v,v),0,1);err=max(err,abs(w-pooled));ends[0]+=w==0;ends[1]+=w==1
        loss=np.sum((e-w*v)**2);grid=np.min(np.sum((e[:,None]-v[:,None]*g)**2,axis=0));max_excess=max(max_excess,loss-grid);assert loss<=grid+1e-10 and abs(w-pooled)<1e-12
    assert pooled_weight([(np.ones(3),np.ones(3),np.zeros(3))])==.5
    out=dict(random_tests=1000,max_objective_excess_over_grid=max_excess,max_pooled_concatenated_difference=err,lower_endpoint=ends[0],upper_endpoint=ends[1],zero_disagreement_fallback='passed',model_training_fits=0)
    Path(__file__).with_name('calibration_pool_tests.json').write_text(json.dumps(out,indent=2));print(out)
