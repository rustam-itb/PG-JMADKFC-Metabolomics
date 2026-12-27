"""Recompute manuscript summaries from immutable raw records and prepared matrices.
Writes only to a separate output directory. No tuning or model retraining.
"""
import argparse, hashlib, itertools, json, os, sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]
os.environ.update(json.loads((R/'P10G4R5c_Factorial/environment_amd.json').read_text())['env'])
import numpy as np, pandas as pd
K=['dataset','mechanism','rate','seed']; M=['ARI','NMI','ACC']; D=['RMSE','MAE','observed_mse','below_floor']; Q=M+D
E=R/'FR_Z01_evidence'; V=R/'FR_Z01_final_validation'; S=R/'FR_Z01_strength'; F=R/'P10G4R1_Reproducibility/frozen'
def load(p): return pd.read_json(p,lines=True,precise_float=True)
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check(data, plan, keys):
    assert data.status.eq('success').all() and not data.duplicated(keys).any()
    assert set(map(tuple,data[keys].values))==set(map(tuple,json.loads(plan.read_text())['jobs']))
def matched(data,keys):
    for c in ('mask_sha256','source_sha256'): assert data.groupby(keys)[c].nunique().eq(1).all()
def signs_test(values):
    v=np.asarray(values,float); signs=np.asarray(list(itertools.product([-1,1],repeat=len(v))))
    return float(np.mean(np.abs(signs@v/len(v))>=abs(v.mean())-1e-14))
def contrast(vecs):
    rows=[dict(contrast=n,delta=v.mean(),positive_blocks=int((v>0).sum()),negative_blocks=int((v<0).sum()),p_raw=signs_test(v)) for n,v in vecs.items()]
    x=pd.DataFrame(rows).sort_values('p_raw'); x['p_Holm']=np.minimum(1,np.maximum.accumulate(x.p_raw.to_numpy()*np.arange(len(x),0,-1))); return x

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=R/'verification_outputs')
    ap.add_argument('--archived-svd',action='store_true',help='Use the archived per-mask SVD rows instead of regenerating masks and SVD fits; no PyTorch import required.')
    a=ap.parse_args(); O=a.output.resolve(); archived_svd=a.archived_svd
    if O.exists() and (not O.is_dir() or any(O.iterdir())): ap.error('Output must be a new or empty directory; existing results will not be overwritten.')
    if O==R or R/'results'==O or R/'results' in O.parents: ap.error('Choose a separate verification output directory.')
    O.mkdir(parents=True,exist_ok=True)
    p=load(E/'fits_confirm.jsonl'); g=load(E/'fits_guard.jsonl'); c=load(E/'fits_control.jsonl'); r=load(V/'fits.jsonl'); f=load(V/'fits_controls.jsonl'); s=load(S/'fits.jsonl')
    for d,plan in [(p,E/'plan_confirm.json'),(g,E/'plan_guard.json'),(c,E/'plan_control.json'),(r,V/'plan.json'),(f,V/'plan_controls.json')]: check(d,plan,K+['method'])
    check(s,S/'plan.json',K+['method','gamma']); matched(p,K); matched(r,K)
    z=p.query('method=="Z01"'); assert len(p)==1600 and len(z)==100 and p.groupby('method').size().eq(100).all()
    assert len(g)==100 and len(c)==180 and len(r)==630 and len(f)==300 and len(s)==60
    plan=json.loads((E/'plan_confirm.json').read_text()); assert plan['source_sha256']==digest(E/'run_evidence.py') and plan['source_Z01_sha256']==digest(R/'FR_targeted3/run_targeted.py') and plan['baseline_ledger_sha256']==digest(R/'FR1_multiseed/fits.jsonl')
    for name,h in json.loads((V/'plan.json').read_text())['source_hashes'].items(): assert digest(R/name)==h
    # Dataset bytes and recorded source fingerprints (not independent source-study identity).
    meta=pd.read_csv(R/'manuscript_ready/dataset_metadata_audit.csv')
    for row in meta.itertuples():
        path=F/'data'/f'{row.dataset}_prepared.npz'; assert digest(path)==row.npz_sha256
        with np.load(path,allow_pickle=False) as d:
            assert d['X_log'].shape==(row.n,row.d) and np.isfinite(d['X_log']).all(); assert str(d['source_sha256'])==row.source_sha256
        assert p.loc[p.dataset==row.dataset,'source_sha256'].eq(row.source_sha256).all()
    # Table 6: means, sample SD, paired sign flips and Holm correction.
    summary=p.groupby('method')[M].agg(['mean','std']); summary.columns=['_'.join(x) for x in summary.columns]; summary=summary.sort_values('ARI_mean',ascending=False)
    blocks=p.groupby(['seed','method']).ARI.mean().unstack(); tests=contrast({b:blocks.Z01-blocks[b] for b in blocks if b!='Z01'}).set_index('contrast')
    rng=np.random.default_rng(20261213); ix=rng.integers(0,len(blocks),(20000,len(blocks)))
    for b in tests.index:
        v=(blocks.Z01-blocks[b]).to_numpy(); tests.loc[b,['bootstrap_low','bootstrap_high']]=np.quantile(v[ix].mean(1),[.025,.975])
    summary.join(tests).to_csv(O/'table06_primary.csv'); assert (tests.p_Holm<.05).all() and (tests.delta>0).all()
    # Dataset and scenario results, including all unfavorable outcomes.
    p.groupby(['dataset','method'])[M].mean().unstack().to_csv(O/'table07_dataset.csv')
    p.groupby(['dataset','mechanism','method'])[M].mean().to_csv(O/'table08_scenarios_all_methods.csv')
    pd.DataFrame([dict(excluded=d,**p[p.dataset!=d].groupby('method').ARI.mean().to_dict()) for d in sorted(p.dataset.unique())]).to_csv(O/'dataset_exclusion.csv',index=False)
    fact=pd.concat([f,z]); matched(fact,K); assert fact.groupby(K).size().eq(4).all(); fact.groupby('method')[Q].mean().to_csv(O/'table09_factorial.csv')
    a=fact.groupby(['seed','method']).ARI.mean().unstack(); contrast({'completion_given_clustering':a.Z01-a.F01,'clustering_given_completion':a.Z01-a.F10,'interaction':a.Z01-a.F01-a.F10+a.F00}).to_csv(O/'table09_factorial_inference.csv',index=False)
    dev=load(R/'FR_targeted3/fits.jsonl').query('method=="Z01"'); est=pd.concat([c,dev]); matched(est,K); est.groupby('method')[Q].mean().to_csv(O/'table10_estimator_controls.csv')
    guard=pd.concat([g,z]); matched(guard,K); guard.groupby('method')[Q].mean().to_csv(O/'table11_norm_budget.csv'); a=guard.groupby(['seed','method'])[Q].mean(); contrast({m:a.xs('Z01',level='method')[m]-a.xs('X03',level='method')[m] for m in Q}).to_csv(O/'table11_norm_budget_inference.csv',index=False)
    # Table 12: reconstruct the recovery-only rank-five SVD specified in the experimental protocol.
    if archived_svd:
        svd=pd.read_csv(R/'results/svd_recovery_per_mask.csv',float_precision='round_trip')
        assert len(svd)==100 and not svd.duplicated(K).any()
        assert set(map(tuple,svd[K].values))==set(map(tuple,z[K].values))
        assert svd.method.eq('Iterative SVD').all() and np.isfinite(svd[['RMSE','MAE']]).all().all()
    else:
        sys.path.insert(0,str(F/'src')); import JMADKFC_diagnostic_worker as w
        rows=[]
        for row in z.itertuples():
            with np.load(F/'data'/f'{row.dataset}_prepared.npz',allow_pickle=False) as data: X=data['X_log']
            _,mask=w.generate_missingness(X,row.mechanism,row.rate,random_state=int(row.seed),gamma=3.); mask=mask.astype(bool)
            assert hashlib.sha256(mask.astype('uint8').tobytes()).hexdigest()==row.mask_sha256
            truth=w.observed_normalize(X,mask)['X_truth_scaled']; y=np.where(mask,truth,0.)
            for _ in range(15):
                u,sv,vt=np.linalg.svd(y,full_matrices=False); y=np.where(mask,truth,(u[:,:5]*sv[:5])@vt[:5])
            err=(y-truth)[~mask]; rows.append(dict(**{k:getattr(row,k) for k in K},method='Iterative SVD',RMSE=np.sqrt(np.mean(err**2)),MAE=np.abs(err).mean()))
        svd=pd.DataFrame(rows)
    svd.to_csv(O/'svd_recovery_per_mask.csv',index=False)
    names={'Z01':'PG-JMADKFC','FCM-MICE':'MICE','FCM-KNN':'KNN','FCM-Mean':'Mean','FCM-Median':'Median','FCM-OCS':'FCM-OCS','VKFCM-K-LP-OCS':'VKFCM-K-LP-OCS'}
    rec=pd.concat([p[p.method.isin(names)][K+['method','RMSE','MAE']].assign(method=lambda d:d.method.map(names)),svd]); pivot=rec.pivot(index=K,columns='method',values='RMSE'); stats=rec.groupby('method')[['RMSE','MAE']].agg(['mean','std']); stats.columns=['_'.join(x) for x in stats.columns]; stats['W_PG_lower']=[np.nan if m=='PG-JMADKFC' else int((pivot['PG-JMADKFC']<pivot[m]).sum()) for m in stats.index]; stats.sort_values('RMSE_mean').to_csv(O/'table12_recovery.csv')
    # Table 13: equal rate weighting, not pooled-fit weighting.
    common=['Z01','DEC','MICE+DEC','KNN+DEC','KNN+DFCM','FCM-OCS']; cr=pd.concat([p[p.method.isin(common)],r[r.method.isin(common)&r.rate.isin([.1,.3])]])
    assert len(cr)==960; per=cr.groupby(['method','rate'])[M].mean(); balanced=per.groupby('method').mean().add_prefix('balanced_'); rate=per.ARI.unstack().rename(columns={.1:'ARI_10',.2:'ARI_20',.3:'ARI_30'}); rate.join(balanced).sort_values('balanced_ARI',ascending=False).to_csv(O/'table13_cross_rate.csv'); per.to_csv(O/'cross_rate_all_metrics.csv')
    r[r.method.isin(common)].groupby(['mechanism','rate','method'])[M].mean().to_csv(O/'table14_additional_scenarios.csv')
    # Table 15: gamma=3 reuses the first three primary seeds; 60 new fits at 1,5.
    gamma=pd.concat([s,z[z.seed.isin(s.seed.unique())].assign(gamma=3.)]); assert len(gamma)==90 and gamma.groupby(['mechanism','gamma']).size().eq(15).all(); strength=gamma.groupby(['mechanism','gamma'])[Q].mean(); strength.to_csv(O/'table15_strength.csv')
    # Table 16: structural summaries of the archived robustness prototypes.
    from scipy.stats import spearmanr
    structure=[]
    for dataset, df in r.query('method=="Z01"').groupby('dataset'):
        contrasts=np.asarray(df.abs_prototype_contrast.tolist(),float)
        observed=np.asarray(df.observed_contrast.tolist(),float)
        rho=[]; top=[]
        for v,b in zip(contrasts,observed):
            good=np.isfinite(b); rho.append(float(spearmanr(v[good],b[good]).statistic)); top.append(set(np.argsort(-v)[:5]))
        assert np.allclose(rho,df.profile_contrast_rho.to_numpy(),atol=1e-12)
        jacc=[len(x&y)/len(x|y) for x,y in itertools.combinations(top,2)]
        structure.append(dict(dataset=dataset,n=len(df),mean_spearman=np.mean(rho),min_spearman=min(rho),max_spearman=max(rho),mean_pairwise_top5_jaccard=np.mean(jacc)))
    pd.DataFrame(structure).to_csv(O/'table16_structural_interpretation.csv',index=False)
    audit={'primary_fits':len(p),'primary_conditions':len(z),'primary_methods':p.method.nunique(),'significant_positive_ARI_contrasts':int(((tests.delta>0)&(tests.p_Holm<.05)).sum()),'factorial_fits':len(fact),'new_factorial_controls':len(f),'development_estimator_fits':len(est),'guard_control_fits':len(g),'robustness_fits_including_internal_control':len(r),'cross_rate_evaluations':len(cr),'strength_fits_including_reused':len(gamma),'recovery_only_SVD_fits_recomputed':0 if archived_svd else len(svd),'recovery_only_SVD_archived_rows':len(svd) if archived_svd else 0,'prepared_matrices_verified':len(meta),'scope':('Archived-fit and archived SVD-row verification; no model retraining, SVD replay or independent biological validation.' if archived_svd else 'Archived-fit verification plus deterministic SVD recovery; no neural retraining or independent biological validation.')}
    (O/'verification_report.json').write_text(json.dumps(audit,indent=2)+'\n'); print(json.dumps(audit,indent=2))
if __name__=='__main__': main()
