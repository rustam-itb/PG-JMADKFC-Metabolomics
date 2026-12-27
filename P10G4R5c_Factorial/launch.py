import os,sys,json,subprocess
from pathlib import Path
p=Path(__file__).resolve().parent;lock=json.loads((p/'environment_lock.json').read_text());env=os.environ.copy();env.update(lock['env']);subprocess.run([sys.executable,str(p.parent/'P10G4R1_Reproducibility'/'verify_environment.py')],env=env,check=True);subprocess.run([sys.executable,str(p/'run_confirmation.py'),*sys.argv[1:]],env=env,check=True)
