"""E7 stress panel. Frozen E6b fitting path; only mask generation overridden locally."""
from run_e6b import *
import run_e6b as e6
DS=['MTBLS161','MTBLS404','human_cachexia','plasma_nmr','ST000688']
SEEDS=e6.SEEDS[:5]
PANEL=[('PG-JMADKFC','primary'),('MICE+DEC','primary'),('KNN+DEC','primary'),('FCM-OCS','primary'),('VKFCM-K-LP-OCS','primary'),('MICE+DEC','default')]
assert set(PANEL)<=set(e6.PAIRS),e6.PAIRS
SCENARIOS=[('MCAR',r) for r in [.1,.2,.3,.4,.5]]+[(m,r) for m in ['MAR','MNAR'] for r in [.4,.5]]+[(m+str(g),.2) for m in ['MAR','MNAR'] for g in [1,5]]+[(m,r) for m in ['BLOCK','CORRELATED'] for r in [.2,.4]]
assert len(SCENARIOS)==17
ORIGINAL=None
AUDIT=None

def generate(X,mechanism,missing_rate,random_state=None,**kw):
 global AUDIT
 n,d=X.shape;rate=missing_rate;seed=int(random_state);target=round(n*d*rate);m=mechanism;gamma=3.;tries=0
 if m in ['MAR1','MAR5','MNAR1','MNAR5']:gamma=float(m[-1]);m=m[:-1]
 if m in ['MAR','MNAR','MCAR']:
  for tries in range(1000):
   s=seed if tries==0 else int(np.random.SeedSequence([seed,tries,771]).generate_state(1)[0]);args={} if m=='MCAR' else {'gamma':gamma}
   _,M=ORIGINAL(X,m,rate,random_state=s,**args);M=M.astype(bool)
   if M.sum(0).min()>=2 and M.sum(1).min()>=1:break
  else:raise RuntimeError('mask rejection limit')
 else:
  rng=np.random.default_rng(np.random.SeedSequence([seed,701 if m=='BLOCK' else 702]));rowgroups=np.empty(n,int);colgroups=np.empty(d,int);rowgroups[rng.permutation(n)]=np.arange(n)%max(2,min(5,n//5));colgroups[rng.permutation(d)]=np.arange(d)%max(2,min(6,d//5));
  if m=='BLOCK':score=rng.normal(size=(rowgroups.max()+1,colgroups.max()+1))[rowgroups[:,None],colgroups[None,:]]+1e-6*rng.random((n,d))
  elif m=='CORRELATED':score=1.5*rng.normal(size=n)[:,None]+1.0*rng.normal(size=(n,colgroups.max()+1))[:,colgroups]+.5*rng.normal(size=(n,d))
  else:raise ValueError(m)
  # Reserve two observations per feature and at least one per sample, then remove highest scores.
  reserve=np.zeros((n,d),bool);low=np.argsort(score,axis=0)[:2];reserve[low,np.broadcast_to(np.arange(d),(2,d))]=True
  empty=~reserve.any(1);reserve[np.flatnonzero(empty),np.argmin(score[empty],axis=1)]=True
  eligible=np.flatnonzero(~reserve.ravel());ix=eligible[np.argsort(score.ravel()[eligible])[-target:]];M=np.ones((n,d),bool);M.ravel()[ix]=False
 assert (~M).sum()==target and M.sum(0).min()>=2 and M.sum(1).min()>=1
 # Descriptive mask structure: row-rate dispersion and adjacent same-block correlation are not biological claims.
 AUDIT=dict(mask_retries=tries,actual_rate=float((~M).mean()),min_obs_feature=int(M.sum(0).min()),min_obs_sample=int(M.sum(1).min()),row_missing_sd=float((~M).mean(1).std()),feature_missing_sd=float((~M).mean(0).std()))
 return np.where(M,X,np.nan),M.astype(int)

def init7(src,data):
 global ORIGINAL
 e6.init(src,data)
 import JMADKFC_diagnostic_worker as w,run_one
 ORIGINAL=w.generate_missingness;w.generate_missingness=generate;run_one.generate_missingness=generate

def fit7(job):
 global AUDIT
 AUDIT=None
 r=e6.fit(job)
 if AUDIT:r.update(AUDIT)
 if r.get('membership') is not None:r['sharpness']=float(2*np.abs(np.asarray(r['membership'])-.5).mean())
 return r

def main():
 a=argparse.ArgumentParser();a.add_argument('--root',type=Path,default=Path(__file__).parent);a.add_argument('--workers',type=int,default=4);x=a.parse_args();root=x.root.resolve();out=root/'results';out.mkdir(exist_ok=True);path=out/'fits.jsonl';jobs=[(d,m,r,s,*p) for s,d,(m,r),p in product(SEEDS,DS,SCENARIOS,PANEL)];old=[json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else [];done={tuple(z[k] for k in KEY) for z in old};assert len(done)==len(old) and done<=set(jobs)
 (out/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,seeds=SEEDS,datasets=DS,panel=PANEL,scenarios=SCENARIOS,planned=len(jobs),workers=x.workers),indent=2))
 print('planned',len(jobs),'resume',len(old),flush=True)
 with path.open('a') as log,ProcessPoolExecutor(max_workers=x.workers,initializer=init7,initargs=(root/'src',root/'data')) as pool:
  for f in as_completed([pool.submit(fit7,j) for j in jobs if j not in done]):
   z=f.result();old.append(z);log.write(json.dumps(z,allow_nan=False)+'\n');log.flush()
   if len(old)%25==0 or z['status']!='success':print(len(old),'/',len(jobs),z['status'],z.get('error',''),flush=True)
if __name__=='__main__':main()
