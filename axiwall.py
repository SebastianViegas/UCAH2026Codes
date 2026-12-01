import numpy as np, pandas as pd
from scipy.linalg import solve_banded
Z=np.load('axi_coeffs.npz'); t=Z['t']; xs=Z['x']; rr=Z['r']
sig,eps,cp=5.67e-8,0.95,1004.5
def wall(K,H,L_aer=0.035,dt=0.05):
    lay=[(0.003,10,1700,1000,10),(0.0127,167,2700,900,10),(L_aer,0.03,120,1000,40)]
    dx=[];k=[];rc=[]
    for L,kk,r_,c,n in lay:
        for _ in range(n): dx.append(L/n);k.append(kk);rc.append(r_*c)
    dx,k,rc=map(np.array,(dx,k,rc));N=len(dx)
    G=(dx[:-1]+dx[1:])/(dx[:-1]/k[:-1]+dx[1:]/k[1:])/((dx[:-1]+dx[1:])/2); C=rc*dx/dt
    T=np.full(N,300.);tt=0;out=[];j=0
    while tt<t[-1]:
        Kk=np.interp(tt,t,K);Hh=np.interp(tt,t,H);T0=T[0]
        q0=Kk*(Hh-cp*T0)-eps*sig*T0**4; dq=-Kk*cp-4*eps*sig*T0**3
        ab=np.zeros((3,N));b=C*T;dg=C.copy();dg[:-1]+=G;dg[1:]+=G;dg[0]-=dq
        ab[1]=dg;ab[0,1:]=-G;ab[2,:-1]=-G;b[0]+=q0-dq*T0
        T=solve_banded((1,1),ab,b);tt+=dt
        while j<len(t) and tt>=t[j]: out.append((T[0],T[15],T[-1]));j+=1
    while len(out)<len(t): out.append((T[0],T[15],T[-1]))
    return np.array(out)
res={}
for reg,Kk,Hk in [('lam','Kl','Hl'),('turb','Kt','Ht')]:
    for i in range(1,len(xs)):
        res[(reg,xs[i])]=wall(Z[Kk][:,i],Z[Hk][:,i])
np.save('axiwall.npy',res,allow_pickle=True)
sel=list(range(0,len(t),120))+[len(t)-1]
for reg in ['lam','turb']:
    print(f'\nC-C SURFACE temperature, {reg} (K)')
    print(pd.DataFrame({x:np.round(res[(reg,x)][sel,0]) for x in xs[1:]},index=np.round(t[sel])).to_string())
for reg in ['lam','turb']:
    print(f'\n{reg}: peak surface / peak Al / inner face at landing')
    for x in xs[1:]:
        a=res[(reg,x)]; print(x, round(a[:,0].max()), round(a[:,1].max()), round(a[-1,2]))
print('body radius at stations (mm):',np.round(rr*1000,1))
