from pathlib import Path
import hashlib,itertools,json
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;R=P.parent;k=['dataset','mechanism','rate','seed'];met=['ARI','NMI','ACC','RMSE','MAE','observed_mse','below_floor']
x=pd.read_json(P/'fits_guard.jsonl',lines=True);z=pd.read_json(P/'fits_confirm.jsonl',lines=True).query('method=="Z01"');pl=json.loads((P/'plan_guard.json').read_text());assert x.status.eq('success').all() and not x.duplicated(k).any() and set(map(tuple,x[k+['method']].values))==set(map(tuple,pl['jobs']));assert pl['source']==hashlib.sha256((R/'FR_extension/run_extension.py').read_bytes()).hexdigest()
assert len(x)==len(z)==100;g=pd.concat([x,z]);assert g.groupby(k).size().eq(2).all() and g.groupby(k).mask_sha256.nunique().eq(1).all() and g.groupby(k).source_sha256.nunique().eq(1).all()
a=g.groupby('method')[met].mean();a.to_csv(P/'guard_summary.csv');g.groupby(['method','dataset'])[met].mean().to_csv(P/'guard_dataset_summary.csv');s=g.groupby(['seed','method'])[met].mean().unstack();d=s.xs('Z01',level=1,axis=1)-s.xs('X03',level=1,axis=1);d.to_csv(P/'guard_seed_effects.csv');print(a.to_string());print(d.to_string());print('degen',g.groupby('method').min_cluster.min());signs=np.array(list(itertools.product([-1,1],repeat=len(d))));rows=[]
for col in met:
 v=d[col].to_numpy();obs=v.mean();rows.append(dict(metric=col,delta_Z01_minus_X03=obs,positive_blocks=int((v>0).sum()),negative_blocks=int((v<0).sum()),p_raw=float(np.mean(np.abs(signs@v/len(v))>=abs(obs)-1e-14))))
r=pd.DataFrame(rows).sort_values('p_raw');r['p_Holm_7_metrics']=np.minimum(1,np.maximum.accumulate(r.p_raw.to_numpy()*np.arange(len(r),0,-1)));r.to_csv(P/'guard_contrasts.csv',index=False);print(r.to_string(index=False))
