from pathlib import Path
import sys,json,itertools,hashlib,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
P=Path(__file__).resolve().parent;R=P.parent
sys.path.insert(0,str(R/'FR_Z01_evidence'));import run_evidence as ev
p=ev.p
if __name__=='__main__':
 old=R/'FR_Z01_evidence';plan0=json.loads((old/'plan_confirm.json').read_text());assert plan0['fixed_baselines']==p.b.CFG
 jobs=[(*j[:-1],c) for j in plan0['jobs'] if j[-1]=='Z01' for c in ['F00','F01','F10']];assert len(jobs)==300
 plan=dict(scope='Secondary factorial diagnostic on completed seed-confirmation panel, after primary outcome; Z01 retained, no selection/tuning. F00/F01 disable completion; F00/F10 disable clustering optimization bundle. Z01 records reused.',jobs=jobs,Z01_source_sha256=hashlib.sha256((old/'fits_confirm.jsonl').read_bytes()).hexdigest(),control_source_sha256=hashlib.sha256((old/'run_evidence.py').read_bytes()).hexdigest());(P/'plan_controls.json').write_text(json.dumps(plan,indent=2));out=P/'fits_controls.jsonl';done=set()
 if out.exists():done={tuple(q[k] for k in p.KEY) for q in map(json.loads,out.read_text().splitlines())}
 pending=[j for j in jobs if j not in done];n=int(sys.argv[1]) if len(sys.argv)>1 else len(pending)
 with out.open('a') as f,ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=p.init) as pool:
  for i,fu in enumerate(as_completed([pool.submit(ev.control,j) for j in pending[:n]]),len(done)+1):
   q=fu.result();f.write(json.dumps(q,allow_nan=False)+'\n');f.flush()
   if i%30==0 or q['status']!='success':print(i,len(jobs),q['method'],q['status'],q.get('error',''),flush=True)
