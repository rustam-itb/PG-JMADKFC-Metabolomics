import numpy as np

def coefficients(p,a,y,c,feature=False):
    v=a-p; e=y-p
    vc=v[c]; ec=e[c]; den=float(vc@vc); num=float(vc@ec)
    w=float(np.clip(num/den,0,1)) if den>1e-12 else .5
    if not feature:return w
    rho=10*max(float(np.mean(vc**2)),1e-12)
    ds=np.where(c,v*v,0).sum(0); ns=np.where(c,v*e,0).sum(0)
    return np.clip((ns+rho*w)/(ds+rho),0,1)
