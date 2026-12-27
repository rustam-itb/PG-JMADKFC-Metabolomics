from pathlib import Path
import sys,json,hashlib,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
P=Path(__file__).resolve().parent;R=P.parent
sys.path.insert(0,str(R/'FR_extension'))
import run_extension as e
p=e.p
if __name__=='__main__':
 plan=json.loads((P/'plan_confirm.json').read_text());jobs=[(*j[:-1],'X03') for j in plan['jobs'] if j[-1]=='Z01'];assert len(jobs)==100
 (P/'plan_guard.json').write_text(json.dumps(dict(scope='Secondary matched guard control added after primary seed confirmation; X03 is same alpha/lambda/variance as Z01, but no norm cap. No selection based on these results.',jobs=jobs,source=hashlib.sha256((R/'FR_extension/run_extension.py').read_bytes()).hexdigest()),indent=2));out=P/'fits_guard.jsonl';done=set()
 if out.exists():done={tuple(q[k] for k in p.KEY) for q in map(json.loads,out.read_text().splitlines())}
 pending=[j for j in jobs if j not in done][:int(sys.argv[1]) if len(sys.argv)>1 else len(jobs)]
 with out.open('a') as f,ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=p.init) as pool:
  for i,fu in enumerate(as_completed([pool.submit(e.fit,j) for j in pending]),len(done)+1):
   q=fu.result();f.write(json.dumps(q,allow_nan=False)+'\n');f.flush()
   if i%20==0 or q['status']!='success':print(i,len(jobs),q['status'],q.get('error',''),flush=True)
