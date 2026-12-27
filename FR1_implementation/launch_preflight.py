"""Launch only preflight: no FR development screen or untouched dataset fits."""
import os,sys,json,subprocess
from pathlib import Path
P=Path(__file__).resolve().parent
old=json.loads((P.parent/'P10G4R5c_Factorial/environment_amd.json').read_text());env=os.environ.copy();env.update(old['env'])
subprocess.run([sys.executable,str(P/'test_preflight.py')],env=env,check=True)
