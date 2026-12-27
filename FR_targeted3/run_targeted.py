from pathlib import Path
import sys,json,itertools,hashlib,multiprocessing as mp,inspect,textwrap
from concurrent.futures import ProcessPoolExecutor,as_completed
P=Path(__file__).resolve().parent; R=P.parent
sys.path.insert(0,str(R/'FR1_fixed_baseline_pilot'))
import run_pilot as p
import numpy as np, torch
GRID={'Z01':(2.5,2.,1.,.75),'Z02':(2.5,2.,1.,1.25),'Z03':(2.5,1.5,.03,1.5),'Z04':(2.5,1.5,.03,3.),'Z05':(2.5,2.5,1.,1.),'Z06':(2.5,1.75,.3,1.)}
SEEDS=[100003,100019,100043]; JOBS=[(d,m,.2,s,n) for n in GRID for s,m in itertools.product(SEEDS,['MAR','MNAR']) for d in p.DS]
original_params=p.fr.params; original_step=p.fr.s.Controlled._optimizer_step_diagnostic; original_fit=p.fr.fit_fr
src=textwrap.dedent(inspect.getsource(original_step));src=src.replace('self.epoch_diag.append(float((std<floor).float().mean()));d=r+s*gp','self.epoch_diag.append(float((std<floor).float().mean())); s=min(s,float(self._ratio_cap*torch.linalg.vector_norm(r)/(torch.linalg.vector_norm(gp)+1e-12)));d=r+s*gp')
assert 'self._ratio_cap' in src
namespace=dict(original_step.__globals__);exec(src,namespace); bounded_step=namespace['_optimizer_step_diagnostic']
def fit(job):
 name=job[-1]
 if name not in GRID:return p.fit(job)
 alpha,lam,v,cap=GRID[name];p.GRID[name]=(alpha,lam)
 def params(*args,**kw):
  q=original_params(*args,**kw);q['variance_weight']=v;return q
 def step(self,*args,**kw):
  self._ratio_cap=cap;return bounded_step(self,*args,**kw)
 audit={}
 def wrapped(*args,**kw):
  model,S,a=original_fit(*args,**kw); e=np.asarray(model.epoch_records)
  audit.update(mean_scale=float(e[:,3].mean()),variance_first_order_ok=float(np.mean(e[:,4]+e[:,3]*e[:,5]>=-1e-10)),actual_variance_nonincrease=float(np.mean(e[:,12]-e[:,8]<=1e-10)),actual_influence_nonincrease=float(np.mean(e[:,13]-e[:,9]<=1e-10)))
  return model,S,a
 p.fr.params=params;p.fr.s.Controlled._optimizer_step_diagnostic=step;p.fr.fit_fr=wrapped
 try:
  q=p.fit(job);q.update(variance_weight=v,ratio_cap=cap,**audit);return q
 finally:p.fr.params=original_params;p.fr.s.Controlled._optimizer_step_diagnostic=original_step;p.fr.fit_fr=original_fit

def main():
 old=R/'FR1_multiseed';assert json.loads((old/'plan.json').read_text())['fixed_baselines']==p.b.CFG
 plan=dict(scope='Exploratory safeguard norm-cap tuning; same 30 conditions; fixed historical baseline records; no baseline retuning',grid=GRID,jobs=JOBS,baseline_records_sha256=hashlib.sha256((old/'fits.jsonl').read_bytes()).hexdigest(),selection='Development diagnostics: report all configurations, ranks, dataset wins, mean and worst baseline-relative gaps, observed reconstruction and below-floor diagnostics. No new-seed data used for tuning. No confirmatory claims.',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());(P/'plan.json').write_text(json.dumps(plan,indent=2));out=P/'fits.jsonl';done=set()
 if out.exists():done={tuple(q[k] for k in p.KEY) for q in map(json.loads,out.read_text().splitlines())}
 jobs=[j for j in JOBS if j not in done][:int(sys.argv[1]) if len(sys.argv)>1 else len(JOBS)]
 with out.open('a') as f,ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=p.init) as pool:
  for i,fu in enumerate(as_completed([pool.submit(fit,j) for j in jobs]),len(done)+1):
   q=fu.result();f.write(json.dumps(q,allow_nan=False)+'\n');f.flush()
   if i%10==0 or q['status']!='success':print(i,len(JOBS),q['method'],q['status'],q.get('error',''),flush=True)
 print('DONE',flush=True)
if __name__=='__main__':main()
