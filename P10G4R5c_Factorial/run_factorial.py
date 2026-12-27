import run_screen as s
import run_e6b as b
import numpy as np, torch, json, hashlib, itertools, time, warnings, traceback, multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from JMADKFC_diagnostic_worker import observed_normalize,external_clustering_metrics
P=Path(__file__).resolve().parent
DS=['MTBLS161','MTBLS404','human_cachexia','plasma_nmr','ST000688']; SEEDS=b.SEEDS; CELLS=['F00','F01','F10','F11']
KEY=['dataset','mechanism','rate','seed','cell']
def init():
 s.init()
def fit(job):
 ds,mech,rate,seed,cell=job;row=dict(zip(KEY,job));t=time.perf_counter()
 try:
  with np.load(s.ROOT/'data'/f'{ds}_prepared.npz',allow_pickle=False) as f: Xlog=np.asarray(f['X_log'],float);source=str(f['source_sha256'])
  _,M=s.run_one.generate_missingness(Xlog,mech,rate,random_state=seed,gamma=3.);M=np.asarray(M,bool)
  S=observed_normalize(np.where(M,Xlog,0.),M);X=S['X_obs'];model=s.build(s.Controlled,'I1_mu1_k0.75',X.shape[1],seed); A=int(cell[1]); B=int(cell[2]); model.lambda_cluster=float(B); model.burnin_epochs=50 if A else 199
  with warnings.catch_warnings(record=True) as w:
   warnings.simplefilter('always');pred=model.fit_predict(X,M)
  U=np.asarray(model.membership_,float);C=model.completion_;rec=np.asarray(model.X_reconstructed_);Z=np.asarray(model.latent_);V=np.asarray(model.centers_);records=np.asarray(model.epoch_records)
  c1,m1,_=s.concentration(torch.as_tensor(Z));pre=model.pretrain
  assert all(np.isfinite(a).all() for a in [U,C,rec,Z,V,records]) and all(torch.isfinite(p).all() for p in model.model_.parameters());assert np.array_equal(C[M],model.observed_[M]) and np.array_equal(M,model.M_) and np.max(np.abs(U.sum(1)-1))<=1e-6 and U.min()>=0 and U.max()<=1+1e-6 and np.array_equal(pred,U.argmax(1)) and model.dynamic_updates_==(149 if A else 0) and (A or np.all(C[~M]==0)) and model.separation_+1e-6>=max(model.min_sep_fraction*model._initial_proto_separation,1e-6)
  with np.load(s.ROOT/'data'/f'{ds}_prepared.npz',allow_pickle=False) as f:y=np.asarray(f['y'],np.int64)
  T=(Xlog-S['mu'])/S['sd'];err=C[~M]-T[~M];scores=external_clustering_metrics(y,pred)
  vmask=[j for j in range(M.shape[1]) if (~M[:,j]).sum()>=2];vs=sum(np.var(C[~M[:,j],j]) for j in vmask);vt=sum(np.var(T[~M[:,j],j]) for j in vmask)
  ev=np.linalg.svd(Z-Z.mean(0),compute_uv=False)**2;ev=ev/ev.sum();erank=float(np.exp(-np.sum(ev*np.log(np.clip(ev,1e-30,None)))))
  row.update(status='success',source_sha256=source,mask_sha256=s.hasharr(M.astype('uint8')),pretrain_hash=s.hasharr(pre),**{k:float(scores[k]) for k in ('ARI','NMI','ACC')},RMSE=float(np.sqrt(np.mean(err**2))),MAE=float(np.abs(err).mean()),observed_mse=float(np.mean((rec[M]-X[M])**2)),C0=model.C0,m0=model.m0,C_final=float(c1),m_final=float(m1),E_C=max(0,float(c1)/model.C0-1),E_m=max(0,float(m1)/model.m0-1),effective_rank=erank,hidden_variance_ratio=float(vs/max(vt,1e-12)),below_floor=float(records[:,14].mean()),mean_scale=float(records[:,3].mean()),variance_criterion=float(np.mean(records[:,4]+records[:,3]*records[:,5]>=-1e-10)),entropy=float(np.mean(-np.sum(U*np.log(np.clip(U,1e-12,1)),1))/np.log(2)),sharpness=float(2*np.abs(U-.5).mean()),min_cluster=int(np.bincount(pred,minlength=2).min()),dynamic_updates=int(model.dynamic_updates_),prototype_separation=float(model.separation_),prototype_projection_count=int(model.projection_count_),membership=U.tolist(),pred=pred.tolist(),decoded_prototypes=model.decoded_prototypes_.tolist(),final_latent=Z.tolist(),completed_hash=s.hasharr(C),warning_count=len(w),warning_messages=[str(a.message) for a in w])
 except Exception as e:row.update(status='failed',error=repr(e),traceback=traceback.format_exc())
 row['seconds']=time.perf_counter()-t;return row

def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--repeat',action='store_true');a=p.parse_args();init()
 lock=json.loads((P/'provisional_candidate_lock.json').read_text());assert lock['selected_cell']=='I1_mu1_k0.75';assert json.loads((P/'confirmation_decision.json').read_text())['confirmation_passed'];assert s.CELLS[lock['selected_cell']]==(1,1.,.75)
 for f,h in lock['frozen_file_sha256'].items():assert hashlib.sha256((P/f).read_bytes()).hexdigest()==h,f
 jobs=[(d,m,r,seed,c) for seed,d,m,r,c in itertools.product(SEEDS,DS,['MAR','MNAR'],[.1,.2,.3],CELLS)];assert len(jobs)==1200
 if a.repeat: jobs=[(d,'MAR',.2,SEEDS[0],c) for d in [DS[0],DS[1]] for c in CELLS]
 path=P/('repeat.jsonl' if a.repeat else 'fits_c.jsonl');done=set()
 if path.exists():done={tuple(row[k] for k in KEY) for row in map(json.loads,path.read_text().splitlines())}
 with path.open('a') as f,ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('spawn'),initializer=init) as pool:
  for i,fu in enumerate(as_completed([pool.submit(fit,j) for j in jobs if j not in done]),len(done)+1):
   row=fu.result();f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
   if i%20==0 or row['status']!='success':print(i,'/',len(jobs),row['status'],row.get('error',''),flush=True)
 print('DONE',flush=True)
if __name__=='__main__':main()
