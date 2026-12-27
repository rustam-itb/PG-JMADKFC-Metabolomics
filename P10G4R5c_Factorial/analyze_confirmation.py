"""Apply the unchanged G4R.2 confirmation gates; no label or outer-truth access."""
import json,hashlib,itertools
from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
KEY=['dataset','mechanism','rate','seed'];CELL='I1_mu1_k0.75';CELLS=['R11',CELL]
DS=['MTBLS161','MTBLS404','human_cachexia'];CONDS=[('MAR',.1),('MAR',.3),('MNAR',.1),('MNAR',.3),('CORRELATED',.2),('CORRELATED',.4)];SEEDS=[94007,95003,96001]
rows=[json.loads(l) for l in (P/'fits.jsonl').read_text().splitlines() if l.strip()];assert len(rows)==108,'Incomplete confirmation; no decision'
excluded={'epoch_records','membership','pred','decoded_prototypes','pretrained','final_latent','warning_messages','traceback'}
df=pd.DataFrame([{k:v for k,v in r.items() if k not in excluded} for r in rows]);assert not df.duplicated(KEY+['cell']).any();assert set(map(tuple,df[KEY+['cell']].to_numpy()))=={(d,m,r,s,c) for d,(m,r),s,c in itertools.product(DS,CONDS,SEEDS,CELLS)}
audit=[];mask_matches=0
with np.load(P/'masks.npz') as D:
 for key,g in df.groupby(KEY):
  d,m,r,s=key;tag=f'{d}__{m}__{r}__{s}';o,t,h=[D[tag+'__'+k] for k in ['outer','train','holdout']]
  valid_masks=bool(np.array_equal(t|h,o) and not (t&h).any() and h.sum()==round(.1*o.sum()) and h.sum()>0 and not (o.any(1)&~t.any(1)).any() and t.sum(0).min()>=2)
  checks=[bool((g[f]==hashlib.sha256(a.tobytes()).hexdigest()).all()) for f,a in [('outer_mask_hash',o),('mask_hash',t),('holdout_hash',h)]]
  mask_matches+=sum(int((g[f]==hashlib.sha256(a.tobytes()).hexdigest()).sum()) for f,a in [('outer_mask_hash',o),('mask_hash',t),('holdout_hash',h)])
  same=all(g[f].nunique()==1 for f in ['source_sha256','outer_mask_hash','mask_hash','holdout_hash','holdout_count','outer_observed']);pretrain=bool(len(g)==2 and (g.status=='success').all() and g.pretrain_hash.nunique()==1)
  audit.append(dict(zip(KEY,key),source_sha256=g.source_sha256.iloc[0],outer_mask_hash=g.outer_mask_hash.iloc[0],mask_hash=g.mask_hash.iloc[0],holdout_hash=g.holdout_hash.iloc[0],outer_observed=int(o.sum()),holdout_count=int(h.sum()),training_observed=int(t.sum()),min_observed_feature=int(t.sum(0).min()),min_observed_sample=int(t.sum(1).min()),outer_empty_rows=int((~o.any(1)).sum()),mask_valid=valid_masks,all_hashes_match=all(checks),same_condition=same,pretrain_match=pretrain))
audit=pd.DataFrame(audit);audit.to_csv(P/'mask_pretrain_audit.csv',index=False);df.to_csv(P/'confirmation_fits.csv',index=False)
met=['E_C','E_m','C0','m0','C_final','m_final','holdout_RMSE','observed_mse','below_floor','min_cluster','mean_scale','variance_criterion','influence_criterion','actual_variance_nonincrease','actual_influence_nonincrease'];valid=df[df.status=='success'];agg=valid.groupby('cell')[met].mean().reindex(CELLS);by=valid.groupby(['cell','dataset'])[met].mean();scenario=valid.groupby(['cell','dataset','mechanism','rate'])[met].mean();by.to_csv(P/'by_dataset.csv');scenario.to_csv(P/'by_scenario.csv');valid.groupby(['cell','mechanism','rate'])[met].mean().to_csv(P/'by_mechanism_rate.csv')
ref=agg.loc['R11'];a=agg.loc[CELL];refds=by.loc['R11'];ds=by.loc[CELL];g=df[df.cell==CELL]
common_integrity=bool((df.status=='success').all() and len(df)==108 and np.isfinite(df[met].to_numpy(dtype=float)).all() and audit[['mask_valid','all_hashes_match','same_condition','pretrain_match']].all().all() and ((df.min_cluster>=2)&df.observed_preserved.fillna(False)&df.mask_ok.fillna(False)&df.valid_memberships.fillna(False)&(df.dynamic_updates==149)).all())
prereq=bool(ref.E_C>1e-8 and ref.E_m>1e-8)
checks=[('fit_integrity',common_integrity,1,1,'required'),('reference_amplification',prereq,float(min(ref.E_C,ref.E_m)),1e-8,'>'),('C_reduction',bool(a.E_C<=.8*ref.E_C),a.E_C,.8*ref.E_C,'<='),('m_reduction',bool(a.E_m<=.9*ref.E_m),a.E_m,.9*ref.E_m,'<='),('RMSE_overall',bool(a.holdout_RMSE<=1.05*ref.holdout_RMSE),a.holdout_RMSE,1.05*ref.holdout_RMSE,'<='),('RMSE_by_dataset',bool((ds.holdout_RMSE<=1.1*refds.holdout_RMSE).all() and len(ds)==3),float((ds.holdout_RMSE/refds.holdout_RMSE).max()),1.1,'<='),('observed_MSE',bool(a.observed_mse<=1.1*ref.observed_mse),a.observed_mse,1.1*ref.observed_mse,'<='),('floor',bool(a.below_floor<=ref.below_floor+.05),a.below_floor,ref.below_floor+.05,'<='),('C_by_dataset',bool((ds.E_C<=refds.E_C+.05).all() and len(ds)==3),float((ds.E_C-refds.E_C).max()),.05,'<=')]
gates=pd.DataFrame(checks,columns=['gate','pass','actual','threshold','rule']);gates.to_csv(P/'confirmation_gates.csv',index=False);agg.to_csv(P/'confirmation_summary.csv')
paired=valid.pivot(index=KEY,columns='cell',values=met);contrast=pd.DataFrame(index=paired.index)
for k in met:
 contrast[k+'_R11']=paired[k]['R11'];contrast[k+'_I1']=paired[k][CELL];contrast[k+'_difference']=paired[k][CELL]-paired[k]['R11']
contrast.to_csv(P/'paired_results.csv')
# All metrics below are descriptive. No post-hoc inference or candidate substitution.
cap=np.maximum(1/g.dataset.map({'MTBLS161':59,'MTBLS404':184,'human_cachexia':77}),.75*g.C0)
active=[]
for cell,rr in itertools.groupby(sorted(rows,key=lambda x:x['cell']),key=lambda x:x['cell']):
 ar=np.concatenate([np.asarray(x['epoch_records']) for x in rr if x['status']=='success']);v=ar[:,8]>0;i=ar[:,9]>0;vd=ar[:,4]+ar[:,3]*ar[:,5]>=-1e-10;id_=ar[:,6]+ar[:,3]*ar[:,7]>=-1e-10;va=ar[:,12]-ar[:,8]<=1e-10;ia=ar[:,13]-ar[:,9]<=1e-10
 active.append(dict(cell=cell,epochs=len(ar),active_variance=int(v.sum()),active_influence=int(i.sum()),both_directional=float((vd&id_).mean()),active_variance_direction=float(vd[v].mean()) if v.any() else None,active_influence_direction=float(id_[i].mean()) if i.any() else None,active_variance_actual=float(va[v].mean()) if v.any() else None,active_influence_actual=float(ia[i].mean()) if i.any() else None))
pd.DataFrame(active).to_csv(P/'active_gradient_diagnostics.csv',index=False)
passed=bool(gates['pass'].all());report=dict(decision='PROVISIONAL_LOCK_I1' if passed else 'RETAIN_R11',candidate=CELL,confirmation_passed=passed,failed_gates=gates.loc[~gates['pass'],'gate'].tolist(),fits=len(rows),successes=int((df.status=='success').sum()),matched_conditions=len(audit),mask_hash_matches=mask_matches,pretrain_groups=int(audit.pretrain_match.sum()),epochs=sum(len(x.get('epoch_records',[])) for x in rows),warning_count=sum(len(x.get('warning_messages',[])) for x in rows),degenerate_count=int((df.min_cluster<2).sum()),candidate_cap_attainment=int((g.C_final<=cap).sum()),candidate_no_C_amplification=int((g.E_C==0).sum()),candidate_no_m_amplification=int((g.E_m==0).sum()),candidate_rmse_wins=int((contrast.holdout_RMSE_difference<0).sum()),candidate_rmse_ties=int((contrast.holdout_RMSE_difference==0).sum()),C_reduction_pct=float(100*(1-a.E_C/ref.E_C)),m_reduction_pct=float(100*(1-a.E_m/ref.E_m)),rmse_change_pct=float(100*(a.holdout_RMSE/ref.holdout_RMSE-1)),observed_mse_change_pct=float(100*(a.observed_mse/ref.observed_mse-1)),floor_change_pp=float(100*(a.below_floor-ref.below_floor)),min_cluster_reference=int(df.query('cell=="R11"').min_cluster.min()),min_cluster_candidate=int(g.min_cluster.min()),outer_truth_scored=False,reference_labels_accessed=False)
(P/'confirmation_decision.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(agg.to_string());print(by.to_string());print(gates.to_string(index=False));print(json.dumps(report,indent=2))
