"""P10-G4R.2 mathematical primitives, NOT integrated into the trained model.
C is exact for noncollapsed Z, computed in float64. Never interpret collapsed
Z as uniform influence. No labels, hidden truth, or fitted parameter changes.
"""
import math
import numpy as np
import torch

MIN_MEAN_SQUARED_RADIUS=1e-12

def concentration(Z):
    """Return exact normalized radial-energy concentration, max share, shares.
    A detached common scale avoids squaring extreme magnitudes; the chain rule
    is unchanged by holding this scale fixed since C is scale invariant.
    Fail closed for degenerate or nonfinite embeddings.
    """
    z=Z.to(torch.float64)
    if z.ndim!=2 or len(z)<2 or not torch.isfinite(z).all():
        raise ValueError('invalid embedding')
    x=z-z.mean(0,keepdim=True)
    scale=x.detach().abs().max()
    if not bool(scale>0): raise ValueError('collapsed latent geometry')
    xs=x/scale
    e=xs.square().sum(1); T=e.sum()
    # log domain avoids under/overflow when testing physical radius.
    if float(2*torch.log(scale)+torch.log(T.detach()/len(z)))<=math.log(MIN_MEAN_SQUARED_RADIUS):
        raise ValueError('near-collapsed latent geometry')
    w=e/T
    return w.square().sum(),w.max(),w

def cap_loss(Z, C0, kappa=1.):
    C,m,w=concentration(Z)
    if not 0<kappa<=1 or not math.isfinite(C0) or C0<1/len(Z)-1e-12 or C0>1+1e-12:
        raise ValueError('invalid reference')
    cap=max(1/len(Z),kappa*C0)
    loss=0.5*torch.relu((C-cap)/C0).square()
    return loss,C,m,cap

def analytic_gradient(Z):
    z=np.asarray(Z,dtype=np.float64);x=z-z.mean(0);e=np.sum(x*x,axis=1);T=e.sum()
    if T/len(z)<=MIN_MEAN_SQUARED_RADIUS:raise ValueError('collapsed')
    w=e/T;C=w@w
    a=(w-C)[:,None]*x
    return 4/T*(a-a.mean(0))

def choose_scale(constraints):
    """Lexicographic minimization of positive violations, then max s.
    Input list of (A,B), variance before influence. Real scalar interval [0,1].
    No arbitrary tolerance in the decision; diagnostic tolerances are separate.
    """
    lo,hi=0.,1.
    for a,b in constraints:
        a,b=float(a),float(b)
        if not math.isfinite(a) or not math.isfinite(b):raise ValueError('nonfinite directional criterion')
        l,h=a+b*lo,a+b*hi
        if l>=0 and h>=0:continue
        if l<0 and h<0:
            if b>0:lo=hi
            elif b<0:hi=lo
            continue
        # one feasible endpoint: intersect via affine root, clamp roundoff
        root=min(hi,max(lo,-a/b))
        if b>0:lo=root
        elif b<0:hi=root
    return hi

def max_share_bound(C,n):
    return min((n-1)/n,(1+math.sqrt(max(0,(n-1)*(n*C-1))))/n)
