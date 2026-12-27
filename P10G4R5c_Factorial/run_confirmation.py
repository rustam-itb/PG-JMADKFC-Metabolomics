"""Execute only the candidate frozen at screening, against fresh R11."""
from run_screen import *
D=Path(__file__).resolve().parent
CONDS_CONFIRM=[('MAR',.1),('MAR',.3),('MNAR',.1),('MNAR',.3),('CORRELATED',.2),('CORRELATED',.4)]
SEEDS_CONFIRM=[94007,95003,96001]
def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 lock=json.loads((D/'screening_recommendation.json').read_text());cell=lock['cell'];assert cell=='I1_mu1_k0.75' and CELLS[cell]==(1,1.,.75)
 for f,h in lock['frozen_source_sha256'].items():assert hashlib.sha256((D/f).read_bytes()).hexdigest()==h,f
 assert all(r['pass_all'] for r in json.loads((D/'reference_audit.json').read_text()))
 init();jobs=[(d,m,r,s,c) for s,d,(m,r),c in itertools.product(SEEDS_CONFIRM,DS,CONDS_CONFIRM,['R11',cell])]
 assert len(jobs)==108
 payload={}
 for s,d,(m,r) in itertools.product(SEEDS_CONFIRM,DS,CONDS_CONFIRM):
  _,M,O,H,_,_=setting(d,m,r,s);tag=f'{d}__{m}__{r}__{s}'
  for k,v in [('outer',O),('train',M),('holdout',H)]:payload[tag+'__'+k]=v.astype('uint8')
 np.savez_compressed(D/'masks.npz',**payload)
 path=D/'fits.jsonl';assert not path.exists()
 with path.open('w') as f,ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('spawn'),initializer=init) as pool:
  for i,fu in enumerate(as_completed([pool.submit(fit,j) for j in jobs]),1):
   row=fu.result();f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
   if i%6==0 or row['status']!='success':print(i,'/',len(jobs),row['status'],row.get('error',''),flush=True)
 print('DONE',flush=True)
if __name__=='__main__':main()
