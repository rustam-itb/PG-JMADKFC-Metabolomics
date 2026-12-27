from pathlib import Path
import hashlib,itertools,json
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;R=P.parent
KEY=['dataset','mechanism','rate','seed'];MET=['ARI','NMI','ACC','RMSE','MAE','observed_mse','below_floor'];
read=lambda path:pd.read_json(path,lines=True)
q=read(P/'fits_confirm.jsonl');c=read(P/'fits_control.jsonl');z=read(R/'FR_targeted3/fits.jsonl').query('method=="Z01"');old=read(R/'FR1_multiseed/fits.jsonl');
plan=json.loads((P/'plan_confirm.json').read_text());plc=json.loads((P/'plan_control.json').read_text());bas=list(plan['fixed_baselines']);
for d,pl in [(q,plan),(c,plc)]:
 assert d.status.eq('success').all() and not d.duplicated(KEY+['method']).any();assert set(map(tuple,d[KEY+['method']].values))==set(map(tuple,pl['jobs']));assert d.groupby(KEY).source_sha256.nunique().eq(1).all() and d.groupby(KEY).mask_sha256.nunique().eq(1).all()
 assert pl['baseline_ledger_sha256']==hashlib.sha256((R/'FR1_multiseed/fits.jsonl').read_bytes()).hexdigest()
 assert pl['source_Z01_sha256']==hashlib.sha256((R/'FR_targeted3/run_targeted.py').read_bytes()).hexdigest()
 assert pl['source_sha256']==hashlib.sha256((P/'run_evidence.py').read_bytes()).hexdigest()
ctl=pd.concat([c,z]);assert ctl.groupby(KEY).mask_sha256.nunique().eq(1).all() and ctl.groupby(KEY).source_sha256.nunique().eq(1).all();assert ctl.groupby('method').size().eq(30).all();assert q.groupby('method').size().eq(100).all();assert q.groupby('seed').size().eq(160).all()
# Matching source identifiers also across new/development cohorts.
assert pd.concat([ctl,q]).groupby('dataset').source_sha256.nunique().eq(1).all()
summary=q.groupby('method')[MET].mean().sort_values('ARI',ascending=False);summary['ARI_rank']=summary.ARI.rank(ascending=False,method='min').astype(int);summary['NMI_rank']=summary.NMI.rank(ascending=False,method='min').astype(int);summary['ACC_rank']=summary.ACC.rank(ascending=False,method='min').astype(int);summary.to_csv(P/'confirmation_ranks.csv');
d=q.groupby(['method','dataset'])[MET].mean();d.to_csv(P/'confirmation_dataset_summary.csv');db=d.loc[bas].reset_index();pg=d.loc['Z01'];best=db.loc[db.groupby('dataset').ARI.idxmax()].set_index('dataset');out=pg[['ARI','NMI','ACC']].copy();out['best_baseline']=best.method;out['baseline_ARI']=best.ARI;out['ARI_rank']=[1+(db.loc[db.dataset==n,'ARI']>pg.loc[n,'ARI']).sum() for n in out.index];out.to_csv(P/'confirmation_dataset_best.csv');
# Exact conditional seed-block sign flip, equal weight per dataset and mechanism; not independent subjects/cohorts.
s=q.groupby(['seed','method']).ARI.mean().unstack();s.to_csv(P/'confirmation_seed_ARI.csv');signs=np.array(list(itertools.product([-1,1],repeat=len(s))));rng=np.random.default_rng(20261213);ix=rng.integers(0,len(s),(20000,len(s)));rows=[]
for b in bas:
 v=(s.Z01-s[b]).values;obs=v.mean();p=float(np.mean(np.abs(signs@v/len(v))>=abs(obs)-1e-14));ci=np.quantile(v[ix].mean(1),[.025,.975]);rows.append(dict(baseline=b,delta_ARI=obs,seed_wins=int((v>0).sum()),seed_losses=int((v<0).sum()),CI_bootstrap_seed_low=ci[0],CI_bootstrap_seed_high=ci[1],p_raw=p))
r=pd.DataFrame(rows).sort_values('p_raw');r['p_Holm']=np.minimum(1,np.maximum.accumulate(r.p_raw.to_numpy()*np.arange(len(r),0,-1)));r['significant_win']=(r.p_Holm<.05)&(r.delta_ARI>0);r.to_csv(P/'confirmation_contrasts.csv',index=False)
cs=ctl.groupby('method')[MET].mean();cs.to_csv(P/'control_summary.csv');ctl.groupby(['method','dataset'])[MET].mean().to_csv(P/'control_dataset_summary.csv');sctl=ctl.groupby(['seed','method'])[MET].mean().unstack();effects=[]
for name,x in [('completion_given_clustering',sctl.xs('Z01',axis=1,level=1)-sctl.xs('F01',axis=1,level=1)),('clustering_given_completion',sctl.xs('Z01',axis=1,level=1)-sctl.xs('F10',axis=1,level=1)),('interaction',sctl.xs('Z01',axis=1,level=1)-sctl.xs('F01',axis=1,level=1)-sctl.xs('F10',axis=1,level=1)+sctl.xs('F00',axis=1,level=1)),('vs_AE_only',sctl.xs('Z01',axis=1,level=1)-sctl.xs('AE_only',axis=1,level=1)),('vs_decoded_prototype_only',sctl.xs('Z01',axis=1,level=1)-sctl.xs('decoded_OCS_only',axis=1,level=1)),('vs_fixed_half',sctl.xs('Z01',axis=1,level=1)-sctl.xs('fixed_half',axis=1,level=1))]:
 for seed,v in x.iterrows():effects.append(dict(contrast=name,seed=int(seed),**v.to_dict()))
e=pd.DataFrame(effects);e.to_csv(P/'control_seed_effects.csv',index=False);e.groupby('contrast')[MET].mean().to_csv(P/'control_contrasts.csv');
print('RANKS\n',summary[['ARI','NMI','ACC','ARI_rank','NMI_rank','ACC_rank']].to_string());print('DATASET\n',out.to_string());print('CONTRASTS\n',r.to_string(index=False));print('CONTROL\n',e.groupby('contrast')[MET].mean().to_string());print('ARI BY SEED\n',e.pivot(index='seed',columns='contrast',values='ARI').to_string());print('Z01 cluster min',q.query('method=="Z01"').min_cluster.min());
(P/'audit.json').write_text(json.dumps(dict(controls_new=len(c),controls_reused_Z01=len(z),new_seed_evaluations=len(q),new_seed_baseline_fits=len(q.query('method in @bas')),new_seed_candidate_fits=len(q.query('method=="Z01"')),baseline_retuning=0,matched_masks_and_sources=True,seed_blocks=int(q.seed.nunique()),fixed_cohorts=5,significant_ARI_wins=int(r.significant_win.sum()),seed_inference='exact two-sided sign-flip under sign exchangeability; Holm across 15 contrasts, seed-block bootstrap CI descriptive conditional on fixed development datasets. Not independent biological validation.'),indent=2))
