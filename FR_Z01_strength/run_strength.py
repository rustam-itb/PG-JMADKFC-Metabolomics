from pathlib import Path
import json,sys,itertools,hashlib,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
P=Path(__file__).resolve().parent;R=P.parent
sys.path.insert(0,str(R/'FR_targeted3'));import run_targeted as t
p=t.p;orig=p.fr.s.run_one.generate_missingness
SEEDS=[120011,120017,120041];KEY=p.KEY
JOBS=[(d,m,.2,s,'Z01',g) for g in [1.,5.] for s,d,m in itertools.product(SEEDS,p.DS,['MAR','MNAR'])]
def fit(j):
 *job,g=j
 def gen(X,mechanism,missing_rate,random_state=None,**kw):
  return orig(X,mechanism,missing_rate,random_state=random_state,**(kw|{'gamma':g}))
 p.fr.s.run_one.generate_missingness=gen
 try:r=t.fit(tuple(job));r['gamma']=g;return r
 finally:p.fr.s.run_one.generate_missingness=orig
if __name__=='__main__':
 plan=dict(scope='Secondary fixed Z01 sensitivity only, no baseline inference or retuning. Same three preordered seed blocks as earlier factorial subset. Gamma 3 results reused from original primary confirmation; gamma 1 and 5 all conditions included.',jobs=JOBS,params=[2.5,2.,1.,.75],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());(P/'plan.json').write_text(json.dumps(plan,indent=2));out=P/'fits.jsonl';done=set()
 if out.exists():done={tuple(r[k] for k in KEY+['gamma']) for r in map(json.loads,out.read_text().splitlines())}
 pending=[j for j in JOBS if j not in done];n=int(sys.argv[1]) if len(sys.argv)>1 else len(pending)
 with out.open('a') as f,ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=p.init) as pool:
  for i,q in enumerate(as_completed([pool.submit(fit,j) for j in pending[:n]]),len(done)+1):
   r=q.result();f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
   if i%10==0 or r['status']!='success':print(i,len(JOBS),r['status'],r.get('error',''),flush=True)
