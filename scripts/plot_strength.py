"""Recreate a vector Figure 6 from the verified Table 15 summary."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,default=R/'results/table15_strength.csv');ap.add_argument('--output',type=Path,default=R/'results/figures');a=ap.parse_args();a.output.mkdir(exist_ok=True,parents=True)
d=pd.read_csv(a.input)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(8.3,3.65),layout='constrained')
for ax,metric,title,label in zip(axes,['ARI','RMSE'],['(a) External agreement','(b) Missing-entry recovery'],['Mean ARI','Mean RMSE']):
    for mech,style,marker in [('MAR','-','o'),('MNAR','--','s')]:
        x=d[d.mechanism==mech].sort_values('gamma');ax.plot(x.gamma,x[metric],linestyle=style,marker=marker,color='black',lw=1.6,label=mech)
    ax.set_title(title);ax.set_xlabel(r'Missingness strength $\gamma$');ax.set_ylabel(label);ax.set_xticks([1,3,5]);ax.grid(alpha=.23);ax.legend(loc='lower left' if metric=='ARI' else 'upper left',frameon=False)
for ext in ['pdf','png','svg']:fig.savefig(a.output/f'Fig6_Missingness_strength.{ext}',dpi=350,bbox_inches='tight')
plt.close(fig)
