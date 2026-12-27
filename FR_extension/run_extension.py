from pathlib import Path
import sys,json,itertools,hashlib,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
P=Path(__file__).resolve().parent; R=P.parent
sys.path.insert(0,str(R/'FR1_fixed_baseline_pilot'))
import run_pilot as p
GRID={'X01':(2.5,1.5,.1),'X02':(2.5,2.,.3),'X03':(2.5,2.,1.),'X04':(2.5,1.5,.3)}
SEEDS=[100003,100019,100043]; JOBS=list((d,m,.2,s,n) for n in GRID for s,m in itertools.product(SEEDS,['MAR','MNAR']) for d in p.DS)
original_params=p.fr.params

def fit(job):
 name=job[-1];alpha,lam,v=GRID[name];p.GRID[name]=(alpha,lam)
 def params(*args,**kw):
  q=original_params(*args,**kw);q['variance_weight']=v;return q
 p.fr.params=params
 try:
  q=p.fit(job);q['variance_weight']=v;return q
 finally:p.fr.params=original_params

def main():
 previous=R/'FR1_multiseed'; old=json.loads((previous/'plan.json').read_text()); assert old['fixed_baselines']==p.b.CFG
 plan=dict(scope='additional development-only screen after T09; same 30 conditions, no baseline retuning; not confirmatory',grid=GRID,jobs=JOBS,baseline_records_sha256=hashlib.sha256((previous/'fits.jsonl').read_bytes()).hexdigest(),selection='Report all configurations; compare mean ARI and all original engineering gates; no final lock from reused development panel.')
 (P/'plan.json').write_text(json.dumps(plan,indent=2));out=P/'fits.jsonl';done=set()
 if out.exists(): done={tuple(q[k] for k in p.KEY) for q in map(json.loads,out.read_text().splitlines())}
 jobs=[j for j in JOBS if j not in done][:int(sys.argv[1]) if len(sys.argv)>1 else len(JOBS)]
 with out.open('a') as f,ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=p.init) as pool:
  for i,fu in enumerate(as_completed([pool.submit(fit,j) for j in jobs]),len(done)+1):
   q=fu.result();f.write(json.dumps(q,allow_nan=False)+'\n');f.flush()
   if i%10==0 or q['status']!='success': print(i,len(JOBS),q['method'],q['status'],q.get('error',''),flush=True)
 print('DONE',flush=True)
if __name__=='__main__':main()
