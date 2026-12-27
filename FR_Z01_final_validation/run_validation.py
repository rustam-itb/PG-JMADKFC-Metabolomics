from pathlib import Path
import sys,json,itertools,hashlib,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
P=Path(__file__).resolve().parent;R=P.parent
sys.path.insert(0,str(R/'FR_Z01_evidence'));import run_evidence as ev
p=ev.p;fr=p.fr;t=ev.t
import numpy as np
import run_e7 as stress
import JMADKFC_diagnostic_worker as w
sys.path.insert(0,str(R/'FR_extension'));import run_extension as ext
SEEDS=[130003,130021,130027]
SCENARIOS=[('MAR',.1),('MNAR',.1),('MAR',.3),('MNAR',.3),('BLOCK',.4),('CORRELATED',.4)]
METHODS=['Z01','X03','DEC','MICE+DEC','KNN+DEC','KNN+DFCM','FCM-OCS']
original_fit=fr.fit_fr

def init():
 p.init();stress.ORIGINAL=w.generate_missingness;w.generate_missingness=stress.generate;fr.s.run_one.generate_missingness=stress.generate

def fit(j):
 if j[-1]=='Z01':
  extra={}
  def capture(*args,**kw):
   m,S,a=original_fit(*args,**kw); U=np.asarray(m.membership_); V=np.asarray(m.centers_);D=np.asarray(m._decode_numpy(V.astype(float))); X=np.asarray(m.observed_);O=np.asarray(m.M_,bool);W=U**m.alpha
   den=W.T@O.astype(float); means=np.divide(W.T@np.where(O,X,0),den,out=np.full_like(den,np.nan),where=den>0)
   valid=np.isfinite(means).all(0); contrast=np.abs(D[0]-D[1]); obs=np.abs(means[0]-means[1]);
   from scipy.stats import spearmanr
   rho=spearmanr(contrast[valid],obs[valid]).statistic
   extra.update(decoded_prototypes=D.tolist(),abs_prototype_contrast=contrast.tolist(),observed_contrast=[float(x) if np.isfinite(x) else None for x in obs],profile_contrast_rho=float(rho) if np.isfinite(rho) else None)
   return m,S,a
  t.original_fit=capture
  try:q=t.fit(j);q.update(extra);return q
  finally:t.original_fit=original_fit
 if j[-1]=='X03':return ext.fit(j)
 return p.fit(j)

def main():
 assert json.loads((R/'FR_Z01_evidence/plan_confirm.json').read_text())['fixed_baselines']==p.b.CFG
 jobs=[(d,m,r,s,c) for m,r in SCENARIOS for s in SEEDS for d,c in itertools.product(p.DS,METHODS)]
 plan=dict(scope='Secondary fixed-candidate robustness diagnostic, selected fixed baseline panel; no retuning, no candidate switching. Three new seed blocks. All six scenarios retained.',candidate=[2.5,2.,1.,.75],seeds=SEEDS,scenarios=SCENARIOS,methods=METHODS,baseline_parameters=p.b.CFG,jobs=jobs,source_hashes={str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),R/'FR_targeted3/run_targeted.py',R/'FR1_implementation/fr_core.py',R/'FR_extension/run_extension.py',p.ROOT/'run_e7.py']})
 (P/'plan.json').write_text(json.dumps(plan,indent=2));out=P/'fits.jsonl';done=set()
 if out.exists():done={tuple(q[k] for k in p.KEY) for q in map(json.loads,out.read_text().splitlines())}
 pending=[j for j in jobs if j not in done];n=int(sys.argv[1]) if len(sys.argv)>1 else len(pending)
 with out.open('a') as f,ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=init) as pool:
  for i,fu in enumerate(as_completed([pool.submit(fit,j) for j in pending[:n]]),len(done)+1):
   q=fu.result();f.write(json.dumps(q,allow_nan=False)+'\n');f.flush()
   if i%35==0 or q['status']!='success':print(i,len(jobs),q['method'],q['status'],q.get('error',''),flush=True)
if __name__=='__main__':main()
