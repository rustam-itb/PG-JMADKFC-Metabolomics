from pathlib import Path
import pandas as pd,numpy as np,itertools,hashlib,zipfile,json
P=Path(__file__).resolve().parent; R=P.parent
stages={'4a_d':('P10G4R5eR4a_Operational','PG_JMADKFC_Round2_P10G4R5eR4a_d_Operational.zip'),'4b':('P10G4R5eR4b_Benchmark','PG_JMADKFC_Round2_P10G4R5eR4b_Benchmark.zip'),'4c':('P10G4R5eR4c_Factorial','PG_JMADKFC_Round2_P10G4R5eR4c_Factorial.zip'),'4e':('P10G4R5eR4e_Mechanism','PG_JMADKFC_Round2_P10G4R5eR4e_Mechanism.zip')}
checks=[]
for stage,(folder,zname) in stages.items():
 with zipfile.ZipFile(R/zname) as z:
  assert z.testzip() is None
  mn=[n for n in z.namelist() if n.endswith('/SHA256SUMS.txt') or n=='SHA256SUMS.txt']; assert len(mn)==1
  prefix=mn[0].rsplit('SHA256SUMS.txt',1)[0]
  for line in z.read(mn[0]).decode().splitlines():
   if not line.strip():continue
   h,n=line.split(None,1); n=n.strip().lstrip('*'); n=n.removeprefix('./'); a=hashlib.sha256(z.read(prefix+n)).hexdigest(); local=R/folder/n
   checks.append(dict(stage=stage,file=n,expected=h,archive_match=a==h,local_match=local.exists() and hashlib.sha256(local.read_bytes()).hexdigest()==h))
assert all(x['archive_match'] for x in checks);pd.DataFrame(checks).to_csv(P/'archive_integrity.csv',index=False)
K=['dataset','mechanism','rate','seed']; metrics=['ARI','NMI','ACC','RMSE','MAE']; A=pd.read_csv(R/stages['4a_d'][0]/'all_fits.csv'); B=pd.read_csv(R/stages['4b'][0]/'all_matched_fits.csv'); C=pd.read_csv(R/stages['4c'][0]/'all_fits.csv'); E=pd.read_csv(R/stages['4e'][0]/'all_fits.csv')
sc=A.query('cell=="SC"').set_index(K).sort_index();gi=A.query('cell=="GI_full"').set_index(K).sort_index();bs=B.query('method=="PG-JMADKFC"').set_index(K).sort_index();cs=C.query('cell=="C11"').set_index(K).sort_index();es=E.query('cell=="SC"').set_index(K).sort_index()
assert len(sc)==len(gi)==len(bs)==len(cs)==len(es)==300
cross=[]
for name,x in [('4b',bs),('4c',cs),('4e',es)]:
 assert sc.index.equals(x.index); d=np.max(np.abs(sc[metrics].to_numpy()-x[metrics].to_numpy())); assert d<1e-12
 cross.append(dict(stage=name,matched=len(x),maximum_metric_difference=d))
base=B.query('method!="PG-JMADKFC"').copy(); ref=gi[['source_sha256','mask_sha256']].reset_index();check=base.merge(ref,on=K,suffixes=('','_gi'),validate='many_to_one');assert len(check)==4500 and (check.source_sha256==check.source_sha256_gi).all() and (check.mask_sha256==check.mask_sha256_gi).all()
assert (bs.source_sha256==gi.source_sha256).all() and (bs.mask_sha256==gi.mask_sha256).all();pd.DataFrame(cross).to_csv(P/'cross_stage_SC_audit.csv',index=False)
# retrospective same-environment diagnostic; not an independent trial, both candidates already exposed
seeds=sorted(B.seed.unique()); assert len(seeds)==10;sign=np.array(list(itertools.product([-1,1],repeat=10)));rng=np.random.default_rng(20261213);ix=rng.integers(0,10,(20000,10));rows=[];ranks=[]
for name,x in [('GI_full',gi),('SC',sc)]:
 f=pd.concat([base,x.reset_index().assign(method='candidate')],ignore_index=True)
 for scope in ['overall']+sorted(f.dataset.unique()):
  q=f if scope=='overall' else f[f.dataset==scope];over=q.groupby('method')[metrics].mean();rank=over[['ARI','NMI','ACC']].rank(ascending=False,method='min');ranks.append(dict(candidate=name,scope=scope,**over.loc['candidate'].to_dict(),**{k+'_rank':int(rank.loc['candidate',k]) for k in rank},strongest_baseline=over.drop('candidate').ARI.idxmax(),strongest_baseline_ARI=over.drop('candidate').ARI.max()))
  w=q.pivot(index=K,columns='method',values='ARI');tmp=[]
  for m in sorted(base.method.unique()):
   d=w.candidate-w[m];blocks=d.groupby('seed').mean().reindex(seeds).to_numpy();assert np.isfinite(blocks).all();lo,hi=np.quantile(blocks[ix].mean(1),[.025,.975]);p=np.mean(abs(sign@blocks/10)>=abs(blocks.mean())-1e-14);tmp.append(dict(candidate=name,scope=scope,method=m,delta=d.mean(),ci_lo=lo,ci_hi=hi,p_raw=p,wins=int((d>1e-12).sum()),ties=int((abs(d)<=1e-12).sum()),losses=int((d< -1e-12).sum())))
  tmp.sort(key=lambda x:x['p_raw']);adj=np.minimum(1,np.maximum.accumulate(np.array([r['p_raw'] for r in tmp])*np.arange(15,0,-1)))
  for r,p in zip(tmp,adj):r['p_holm_15']=p;r['decision']='win' if p<.05 and r['delta']>0 else 'loss' if p<.05 and r['delta']<0 else 'not_significant'
  rows+=tmp
D=pd.DataFrame(rows)
# additional correction across both candidates per scope (30 comparisons); diagnostic only
for scope,g in D.groupby('scope'):
 j=g.sort_values('p_raw').index;D.loc[j,'p_holm_30']=np.minimum(1,np.maximum.accumulate(D.loc[j,'p_raw'].to_numpy()*np.arange(30,0,-1)))
D.to_csv(P/'retrospective_AMD_contrasts.csv',index=False);pd.DataFrame(ranks).to_csv(P/'retrospective_AMD_ranks.csv',index=False)
counts=D.groupby(['candidate','scope','decision']).size().unstack(fill_value=0).reset_index();counts.to_csv(P/'retrospective_AMD_decisions.csv',index=False)
summary={'archive_entries':len(checks),'archive_matches':sum(x['archive_match'] for x in checks),'local_matches':sum(x['local_match'] for x in checks),'local_mismatches':[x for x in checks if not x['local_match']],'matched_GI_baseline_records':len(check),'SC_cross_stage_checks':cross,'new_training_fits':0,'scope':'retrospective diagnostic on already studied cohorts, not confirmation or selection'};(P/'audit_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print(pd.DataFrame(ranks).to_string(index=False));print(counts.to_string(index=False));print(D.query('scope=="overall" and method=="MICE+DEC"').to_string(index=False));print(D.query('scope=="MTBLS404" and method in ["MICE+DEC","DEC"]').to_string(index=False))
