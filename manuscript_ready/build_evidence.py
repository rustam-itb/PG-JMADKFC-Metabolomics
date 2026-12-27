from pathlib import Path
import json, itertools, hashlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent; R=P.parent; E=R/'FR_Z01_evidence'; V=R/'FR_Z01_final_validation'; F=P/'figures'; F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','figure.dpi':140,'savefig.dpi':350})
def save(fig,name):
 fig.tight_layout();fig.savefig(F/(name+'.png'),bbox_inches='tight');fig.savefig(F/(name+'.svg'),bbox_inches='tight');plt.close(fig)
def nm(s):return {'Z01':'PG-JMADKFC','human_cachexia':'Human Cachexia','plasma_nmr':'Plasma NMR'}.get(s,s)
# Exact sign-flip test over the ten matched seed blocks; family of three ARI contrasts.
x=pd.read_csv(V/'secondary_factorial_seed_effects.csv');signs=np.array(list(itertools.product([-1,1],repeat=10)));a=[]
for name,g in x.groupby('contrast'):
 v=g.ARI.to_numpy();assert len(v)==10
 p=np.mean(np.abs(signs@v)>=abs(v.sum())-1e-12);a.append(dict(contrast=name,mean_delta_ARI=v.mean(),positive_blocks=int(sum(v>0)),negative_blocks=int(sum(v<0)),p_raw=p))
a=pd.DataFrame(a).sort_values('p_raw');a['p_Holm']=np.minimum(1,np.maximum.accumulate(a.p_raw.to_numpy()*np.arange(len(a),0,-1)));a.to_csv(P/'factorial_inference.csv',index=False)
# Compact paper tables, with all rows including unfavorable results.
rank=pd.read_csv(E/'confirmation_ranks.csv');fact=pd.read_csv(V/'secondary_factorial_summary.csv');ds=pd.read_csv(E/'confirmation_dataset_best.csv');rob=pd.read_csv(V/'robustness_scenario_best.csv');guard=pd.read_csv(E/'guard_summary.csv');inter=pd.read_csv(V/'interpretability_summary.csv');stat=pd.read_csv(E/'confirmation_contrasts.csv');full=pd.read_json(E/'fits_confirm.jsonl',lines=True,precise_float=True)
assert len(full)==1600 and full.status.eq('success').all();assert len(pd.read_json(V/'fits_controls.jsonl',lines=True))==300
for f in [rank,fact,ds,guard,inter]:
 if 'method' in f.columns:f['method']=f.method.map(nm)
 if 'dataset' in f.columns:f['dataset']=f.dataset.map(nm)
# Figures 2–7 (draft numbering); grayscale and hatches preserve distinction without color.
fig,ax=plt.subplots(figsize=(7.1,6));r=rank.sort_values('ARI');bars=ax.barh(r.method,r.ARI,color=['#232323' if i=='PG-JMADKFC' else '#b9b9b9' for i in r.method]);ax.set(xlabel='Mean adjusted Rand index (ARI)',xlim=(0,.115));ax.bar_label(bars,fmt='%.4f',padding=2,fontsize=8);save(fig,'Fig2_overall_ARI')
fig,ax=plt.subplots(figsize=(7.5,3.7));j=np.arange(len(ds));ax.bar(j-.19,ds.ARI,.38,label='PG-JMADKFC',color='#333333');ax.bar(j+.19,ds.baseline_ARI,.38,label='Best external baseline',color='#c4c4c4',edgecolor='#777777',hatch='//');ax.set_xticks(j,ds.dataset,rotation=20,ha='right');ax.set_ylabel('Mean ARI');ax.legend(frameon=False);save(fig,'Fig3_dataset_ARI')
fig,ax=plt.subplots(figsize=(6.7,3.8));f=fact.set_index('method');ax.plot([0,1],[f.loc['F00','ARI'],f.loc['F10','ARI']],marker='o',linestyle='--',color='#666666',label='Clustering optimization off');ax.plot([0,1],[f.loc['F01','ARI'],f.loc['PG-JMADKFC','ARI']],marker='s',color='#222222',label='Clustering optimization on');ax.set_xticks([0,1],['Completion off','Completion on']);ax.set_ylabel('Mean ARI');ax.legend(frameon=False,loc='upper left');save(fig,'Fig4_factorial')
fig,ax=plt.subplots(figsize=(7.5,3.8));j=np.arange(len(rob));ax.bar(j-.19,rob.ARI,.38,color='#333333',label='PG-JMADKFC');ax.bar(j+.19,rob.best_baseline_ARI,.38,color='#c4c4c4',edgecolor='#777777',hatch='//',label='Best of five external baselines');ax.set_xticks(j,[f'{m} {r:.0%}' for m,r in zip(rob.mechanism,rob.rate)],rotation=25,ha='right');ax.set_ylabel('Mean ARI');ax.legend(frameon=False);save(fig,'Fig5_robustness')
fig,ax=plt.subplots(figsize=(6.7,3.4));g=guard.set_index('method');cols=['observed_mse','below_floor'];ratio=np.array([g.loc['PG-JMADKFC',c]/g.loc['X03',c] for c in cols]);j=np.arange(2);ax.bar(j-.19,[1,1],.38,color='#c4c4c4',edgecolor='#777777',hatch='//',label='Without norm cap');ax.bar(j+.19,ratio,.38,color='#333333',label='With norm cap');ax.set_xticks(j,['Observed MSE','Below-floor fraction']);ax.set_ylabel('Ratio to no-cap control');ax.legend(frameon=False);ax.set_ylim(0,1.3);save(fig,'Fig6_safeguard')
fig,ax=plt.subplots(figsize=(7.5,3.8));j=np.arange(len(inter));ax.bar(j-.19,inter.mean_spearman,.38,color='#333333',label='Mean Spearman rank agreement');ax.bar(j+.19,inter.mean_pairwise_top5_jaccard,.38,color='#c4c4c4',edgecolor='#777777',hatch='//',label='Mean top-5 Jaccard');ax.set_xticks(j,inter.dataset,rotation=20,ha='right');ax.set_ylim(0,1.05);ax.legend(frameon=False,fontsize=9);save(fig,'Fig7_interpretability')
# All development configurations (not used as independent evidence).
# Use complete archived ledgers, avoiding repeated rows when later packages copied records.
ledgers=[R/'FR1_multiseed/fits.jsonl',*sorted((P/'tuning_archive').glob('*/fits.jsonl'))];dev=[]
for p in ledgers:
 d=pd.read_json(p,lines=True,precise_float=True);dev.append(d)
dev=pd.concat(dev,ignore_index=True);dev=dev[dev.method.str.fullmatch(r'[TXYZ]\d{2}')];dev=dev.drop_duplicates(['dataset','mechanism','rate','seed','method']);d=dev.groupby('method').agg(n=('ARI','size'),ARI=('ARI','mean'),NMI=('NMI','mean'),ACC=('ACC','mean'));d.to_csv(P/'available_tuning_ledger_summary.csv');d=d[d.n==30]
fig,ax=plt.subplots(figsize=(9.2,3.8));ax.bar(d.index,d.ARI,color=['#222222' if k=='Z01' else '#b9b9b9' for k in d.index]);ax.tick_params(axis='x',rotation=65);ax.set_ylabel('Mean development ARI');ax.set_xlabel('Configuration (T, X, Y, Z)');save(fig,'FigS1_tuning')
# Mean ± sample SD for each dataset-method over 20 conditions, no significance implied.
full['method']=full.method.map(nm);full['dataset']=full.dataset.map(nm);full.groupby(['dataset','method'])[['ARI','NMI','ACC','RMSE','MAE']].agg(['mean','std']).to_csv(P/'dataset_method_mean_sd.csv');full.groupby('method')[['ARI','NMI','ACC']].agg(['mean','std']).to_csv(P/'overall_mean_sd.csv')
# Input provenance and feature audit, separate reported metadata from exact prepared arrays.
meta={'MTBLS161':('Serum','NMR','ME/CFS (34) vs healthy controls (25)','https://pmc.ncbi.nlm.nih.gov/articles/PMC6856029/','Alias only; verified feature-to-source mapping missing. Benchmark count; underlying source identity not independently matched.'),'MTBLS404':('Urine','LC-MS','Male (101) vs female (83), benchmark matrix','https://pmc.ncbi.nlm.nih.gov/articles/PMC6856029/','Alias only. Source paper reports 183 adults, benchmark 184 records; do not claim 184 independent people.'),'human_cachexia':('Urine','1H NMR','Cachexia (47) vs cancer controls (30)','https://rdrr.io/cran/specmine.datasets/man/cachexia.html','Named features; original cohort matrix identity not independently matched.'),'plasma_nmr':('Plasma','1H NMR','Encoded 0 (60) vs 1 (30); clinical identities unverified','https://www.metaboanalyst.ca/MetaboAnalyst/upload/RocUploadView.xhtml','Named features; original cohort and upstream imputation unverified.'),'ST000688':('Serum','LC-MS (reversed-phase ESI TripleTOF)','Benign MS (13) vs SPMS (20)','https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?Mode=Study&StudyID=ST000688','All 33 local IDs and binary labels match official repository sample metadata. Matrix values and upstream preprocessing not independently matched.')}
audit=[];features=[]
for path in sorted((R/'P10G4R1_Reproducibility/frozen/data').glob('*_prepared.npz')):
 k=path.stem.removesuffix('_prepared');m=meta[k]
 with np.load(path,allow_pickle=False) as z:
  X=z['X_log'];y=z['y'];names=z['feature_names'] if 'feature_names' in z.files else z['features'];counts=dict(zip(*np.unique(y,return_counts=True)));audit.append(dict(dataset=k,n=X.shape[0],d=X.shape[1],n_label_0=int(counts[0]),n_label_1=int(counts[1]),finite=bool(np.isfinite(X).all()),specimen=m[0],platform=m[1],reference_groups=m[2],metadata_source=m[3],qualification=m[4],source_sha256=str(z['source_sha256']),npz_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
  for j,n in enumerate(names):features.append(dict(dataset=k,index=j+1,feature=str(n),annotation_status='alias; no biochemical interpretation' if k in ['MTBLS161','MTBLS404'] else 'source table name; not independent chemical verification'))
pd.DataFrame(audit).to_csv(P/'dataset_metadata_audit.csv',index=False);pd.DataFrame(features).to_csv(P/'feature_annotation_audit.csv',index=False)
# tables in LaTeX (no external manuscript numbering assumed)
def tex_table(df,caption,label):
 return '\\begin{table}[htbp]\n\\centering\n\\caption{'+caption+'}\\label{'+label+'}\n'+df.to_latex(index=False,escape=True,float_format=lambda z:f'{z:.6f}',na_rep='--')+'\\end{table}\n'
rankout=rank[['method','ARI','NMI','ACC']].rename(columns={'method':'Method'});factout=fact[['method','ARI','NMI','ACC','RMSE','MAE']].replace({'PG-JMADKFC':'F11 (PG-JMADKFC)'});out=[]
out.append(tex_table(rankout,'Mean clustering performance on 100 matched conditions per method (five cohorts, MAR/MNAR 20\\%, ten seed blocks).','tab:z01-benchmark'))
out.append(tex_table(ds[['dataset','ARI','best_baseline','baseline_ARI','ARI_rank']],'Dataset-specific ARI on the primary confirmation panel.','tab:z01-dataset'))
out.append(tex_table(stat[['baseline','delta_ARI','CI_bootstrap_seed_low','CI_bootstrap_seed_high','p_Holm']],'Paired ARI contrasts; confidence intervals describe seed-block variability conditional on the five cohorts. Holm correction over 15 contrasts.','tab:z01-stat'))
out.append(tex_table(factout,'Complete factorial diagnostic on 100 matched conditions; F11 reuses the primary confirmation results.','tab:z01-factorial'))
out.append(tex_table(a[['contrast','mean_delta_ARI','positive_blocks','p_Holm']],'Secondary exact seed-block sign-flip tests of three ARI factorial contrasts; Holm correction within this diagnostic family.','tab:z01-factorial-contrasts'))
out.append(tex_table(rob[['mechanism','rate','ARI','best_baseline','best_baseline_ARI']],'Stress diagnostic: six additional scenarios; best of five fixed external baselines, not the full panel.','tab:z01-robustness'))
out.append(tex_table(guard[['method','ARI','NMI','ACC','RMSE','MAE','observed_mse','below_floor']],'Matched norm-cap comparison on the primary confirmation conditions; X03 denotes the internal no-cap control.','tab:z01-safeguard'))
out.append(tex_table(inter[['dataset','mean_spearman','mean_pairwise_top5_jaccard']],'Structural prototype agreement and ranking stability across 18 stress fits per dataset.','tab:z01-interpretability'))
(P/'tables.tex').write_text('\n'.join(out));print(a.to_string(index=False));print('FIGURES',len(list(F.glob('*.png'))))
