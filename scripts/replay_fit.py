"""Replay archived fixed-configuration fits without writing to the original ledgers.
Run from repository root. A new output file is required; no parameter selection.
"""
import argparse, json, os, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('panel', choices=['primary','estimator','factorial','guard','robustness','strength'])
    ap.add_argument('--output', type=Path, required=True, help='New JSONL file outside the archive ledgers')
    ap.add_argument('--method', help='Exact archived method ID, e.g. Z01 or FCM-Mean')
    ap.add_argument('--limit', type=int, default=1, help='First N matching jobs; use --all for all jobs')
    ap.add_argument('--all', action='store_true')
    a=ap.parse_args()
    if a.limit<1: ap.error('--limit must be positive')
    if a.output.exists(): ap.error('Output must not already exist')
    os.environ.update(json.loads((R/'P10G4R5c_Factorial/environment_amd.json').read_text())['env'])
    sys.path[:0]=[str(R/x) for x in ['FR_Z01_evidence','FR_Z01_final_validation','FR_Z01_strength','FR_extension']]
    import run_evidence as ev
    if a.panel=='primary': plan='FR_Z01_evidence/plan_confirm.json'; fn=ev.confirm; init=ev.p.init
    elif a.panel=='estimator': plan='FR_Z01_evidence/plan_control.json'; fn=ev.control; init=ev.p.init
    elif a.panel=='factorial': plan='FR_Z01_final_validation/plan_controls.json'; fn=ev.control; init=ev.p.init
    elif a.panel=='guard':
        import run_extension as ext
        plan='FR_Z01_evidence/plan_guard.json'; fn=ext.fit; init=ev.p.init
    elif a.panel=='robustness':
        import run_validation as rv
        plan='FR_Z01_final_validation/plan.json'; fn=rv.fit; init=rv.init
    else:
        import run_strength as rs
        plan='FR_Z01_strength/plan.json'; fn=rs.fit; init=rs.p.init
    jobs=json.loads((R/plan).read_text())['jobs']; jobs=[j for j in jobs if a.method is None or j[4]==a.method]
    if not a.all: jobs=jobs[:a.limit]
    if not jobs: ap.error('No matching jobs')
    init(); a.output.parent.mkdir(parents=True,exist_ok=True)
    failures=0
    with a.output.open('x') as f:
        for job in jobs:
            row=fn(tuple(job)); f.write(json.dumps(row,allow_nan=False)+'\n'); f.flush(); print(job,row.get('status'),flush=True)
            failures+=row.get('status')!='success'
    return int(failures>0)
if __name__=='__main__': raise SystemExit(main())
