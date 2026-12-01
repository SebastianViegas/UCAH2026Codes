"""Axisymmetric heating for blunted Von Karman nose (L=1 m, fineness 5, rb=0.05D) + cylinder to 2 m.
Windward-ray, tangent-cone (Taylor-Maccoll) pressures, Newtonian on sphere cap, Lees local-similarity
laminar heating (Mangler-consistent), Eckert ref-temperature turbulent heating, flux-BC 1-D wall."""
import sys, numpy as np, pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import solve_banded

g, R, Pr, sig, eps, cp = 1.4, 287.0, 0.715, 5.67e-8, 0.95, 1004.5
MUref, Tref, Cs = 1.827e-5, 291.15, 120

def mu(T): return MUref*((Tref+Cs)/(T+Cs))*(T/Tref)**1.5

def atm(z):
    hl=[0,11000,20000,32000,47000,51000,71000,86000]; Tl=[288.15,216.65,216.65,228.65,270.65,270.65,214.65,186.95]
    Ll=[-.0065,0,.001,.0028,0,-.0028,-.002]; z=max(0,min(z,86000)); i=max(k for k in range(7) if z>=hl[k]); P=101325.
    for k in range(i):
        dh=hl[k+1]-hl[k]; P*=np.exp(-9.80665*dh/(287.053*Tl[k])) if Ll[k]==0 else (Tl[k+1]/Tl[k])**(-9.80665/(287.053*Ll[k]))
    T=Tl[i]+Ll[i]*(z-hl[i]); P*=np.exp(-9.80665*(z-hl[i])/(287.053*Tl[i])) if Ll[i]==0 else (T/Tl[i])**(-9.80665/(287.053*Ll[i]))
    return T,P

# ---------- geometry (from team's Von Karman doc) ----------
D=0.2; rb=0.05*D
t1=np.linspace(0,1.3510870508,60); xs=rb*(1-np.cos(t1)); ys=rb*np.sin(t1)
t2=np.linspace(0.3584463917,np.pi,800)[1:]
xv=-0.1237215039*D+2.5618607520*D*(1-np.cos(t2)); yv=0.2820947918*D*np.sqrt(t2-np.sin(2*t2)/2)
xc=np.linspace(1.0,2.0,201)[1:]; yc=np.full_like(xc,D/2)
x=np.r_[xs,xv,xc]; r=np.r_[ys,yv,yc]
s=np.r_[0,np.cumsum(np.hypot(np.diff(x),np.diff(r)))]
th=np.arctan2(np.gradient(r),np.gradient(x))           # local body angle (rad)
nsph=len(xs)
assert abs(x[nsph+len(xv)-1]-1.0)<1e-6

# ---------- Taylor-Maccoll table ----------
def tm_cone(M,thc):
    def surf(beta):
        Mn=M*np.sin(beta); Mn2=np.sqrt((1+.5*(g-1)*Mn**2)/(g*Mn**2-.5*(g-1)))
        dfl=np.arctan(2/np.tan(beta)*(Mn**2-1)/(M**2*(g+np.cos(2*beta))+2)); M2=Mn2/np.sin(beta-dfl)
        V=(2/((g-1)*M2**2)+1)**-.5; vr=V*np.cos(beta-dfl); vt=-V*np.sin(beta-dfl)
        def f(t,y):
            vr,vt=y; a=(g-1)/2*(1-vr**2-vt**2)
            return [vt,(vt**2*vr-a*(2*vr+vt/np.tan(t)))/(a-vt**2)]
        ev=lambda t,y:y[1]; ev.terminal=True
        sol=solve_ivp(f,[beta,1e-3],[vr,vt],events=ev,rtol=1e-8,atol=1e-10)
        if len(sol.t_events[0])==0: return 0.0, sol.y[0,-1], Mn, Mn2
        return sol.t_events[0][0], sol.y_events[0][0][0], Mn, Mn2
    bs=np.arcsin(1/M)+np.r_[np.logspace(-8,-1,40),np.linspace(0.11,np.radians(65)-np.arcsin(1/M),40)]; fs=np.array([surf(b)[0]-thc for b in bs])
    k=np.where(np.sign(fs[:-1])!=np.sign(fs[1:]))[0]
    if len(k)==0: raise RuntimeError((M,thc,fs[:3],fs[-3:]))
    b=brentq(lambda b: surf(b)[0]-thc, bs[k[0]], bs[k[0]+1], xtol=1e-10)
    tc,vr,Mn,Mn2=surf(b)
    Mc=np.sqrt(2/(g-1)*vr**2/(1-vr**2))
    p2=(1+2*g/(g+1)*(Mn**2-1)); T2=p2*(2+(g-1)*Mn**2)/((g+1)*Mn**2)
    M2=np.sqrt(((g-1)*Mn**2+2)/(2*g*Mn**2-(g-1)))/np.sin(b-np.arctan(2/np.tan(b)*(Mn**2-1)/(M**2*(g+np.cos(2*b))+2)))
    T0r=1+.5*(g-1)*M2**2; Tc=T2*T0r/(1+.5*(g-1)*Mc**2); pc=p2*(Tc/T2)**(g/(g-1))
    return pc,Tc,Mc   # ratios to freestream p,T ; cone surface Mach

Mg=np.linspace(2.8,8.2,19); Tg=np.radians(np.r_[0.0,np.arange(1,26,1)])
import os
if os.path.exists('tm.npz'):
    z=np.load('tm.npz'); P_,T_,M_=z['P'],z['T'],z['M']
else:
    P_=np.zeros((len(Mg),len(Tg)));T_=P_.copy();M_=P_.copy()
    for i,Mi in enumerate(Mg):
        for j,tj in enumerate(Tg):
            P_[i,j],T_[i,j],M_[i,j]=(1.0,1.0,Mi) if tj==0 else tm_cone(Mi,tj)
    np.savez('tm.npz',P=P_,T=T_,M=M_)
iP=RegularGridInterpolator((Mg,Tg),P_);iT=RegularGridInterpolator((Mg,Tg),T_);iM=RegularGridInterpolator((Mg,Tg),M_)

# ---------- edge conditions + heating coefficients along windward ray ----------
def edge(Minf,z,alpha_deg):
    Ti,Pi=atm(z); V=Minf*np.sqrt(g*R*Ti); T0=Ti*(1+.5*(g-1)*Minf**2); H0=cp*T0
    # stagnation (normal shock + isentropic)
    p02=Pi*((g+1)*Minf**2/2)**(g/(g-1))*((g+1)/(2*g*Minf**2-(g-1)))**(1/(g-1)); rho02=p02/(R*T0)
    a=np.radians(abs(alpha_deg)); phi=th+a                    # windward inclination
    pe=np.empty_like(s); Te=pe.copy(); ue=pe.copy()
    # sphere cap: modified Newtonian + isentropic from stagnation
    pN=Pi+(p02-Pi)*np.sin(np.clip(phi,0,np.pi/2))**2
    TN=T0*(pN/p02)**((g-1)/g); uN=np.sqrt(np.maximum(2*cp*(T0-TN),0))
    # tangent cone downstream
    pc=Pi*iP(np.c_[np.full_like(phi,Minf),np.clip(phi,Tg[0],Tg[-1])]); Tcn=Ti*iT(np.c_[np.full_like(phi,Minf),np.clip(phi,Tg[0],Tg[-1])])
    Mc=iM(np.c_[np.full_like(phi,Minf),np.clip(phi,Tg[0],Tg[-1])])
    pe[:nsph],Te[:nsph],ue[:nsph]=pN[:nsph],TN[:nsph],uN[:nsph]
    pe[nsph:],Te[nsph:],ue[nsph:]=pc[nsph:],Tcn[nsph:],Mc[nsph:]*np.sqrt(g*R*Tcn[nsph:])
    rhoe=pe/(R*Te)
    dueds=(1/rb)*np.sqrt(2*(p02-Pi)/rho02)
    return dict(Ti=Ti,Pi=Pi,V=V,T0=T0,H0=H0,p02=p02,rho02=rho02,pe=pe,Te=Te,ue=ue,rhoe=rhoe,dueds=dueds)

def heat_coeffs(E,Tw):
    """Return K_lam, K_turb (kg/m^2 s) and Haw_lam, Haw_turb so q = K*(Haw - cp*Tw). Tw: array along s."""
    Te,ue,rhoe,pe=E['Te'],E['ue'],E['rhoe'],E['pe']; Me=ue/np.sqrt(g*R*Te)
    Tst=Te*(0.5+0.039*Me**2+0.5*Tw/Te); rs=pe/(R*Tst); ms=mu(Tst)
    # laminar: Lees local similarity, reference-temperature properties
    integrand=rs*ms*ue*r**2
    I=np.r_[0,np.cumsum(0.5*(integrand[1:]+integrand[:-1])*np.diff(s))]
    Klam=np.zeros_like(s); Klam[1:]=0.332*Pr**(-2/3)*rs[1:]*ms[1:]*ue[1:]*r[1:]/np.sqrt(I[1:])
    # stagnation point: Fay-Riddell sphere
    Klam[0]=0.763*Pr**-0.6*np.sqrt(E['rho02']*mu(E['T0'])*E['dueds'])/cp*cp  # per unit (H0-hw)
    # turbulent: Eckert ref temp flat plate, running length s, x1.15 axisymmetric factor
    Res=np.maximum(rs*ue*np.maximum(s,1e-6)/ms,1.)
    Ktur=1.15*0.0296*Res**-0.2*Pr**(-2/3)*rs*ue
    Ktur[:nsph]=Klam[:nsph]       # keep laminar on the tip
    Hl=cp*Te+np.sqrt(Pr)*ue**2/2; Ht=cp*Te+Pr**(1/3)*ue**2/2
    Hl[0]=Ht[0]=E['H0']
    Re_e=rhoe*ue*s/mu(Te)
    return Klam,Ktur,Hl,Ht,Re_e

if __name__=='__main__':
    d=pd.read_excel(sys.argv[1],header=2); t=d.Time_s.values; M=d.Mach.values; h=d.Altitude_m.values; aoa=d.AOA_deg.values
    st_x=[0.0,0.1,0.25,0.5,0.75,1.0,1.5,1.99]
    idx=[0]+[int(np.argmin(abs(x-xx)+ (np.arange(len(x))<nsph)*9)) for xx in st_x[1:]]
    Ks={k:[] for k in ['Kl','Kt','Hl','Ht','Re']}
    for Mi,zi,ai in zip(M,h,aoa):
        E=edge(Mi,zi,ai)
        # radiative equilibrium wall estimate per station needs Tw; iterate lightly using Tw=800 for props
        Kl,Kt,Hl,Ht,Re=heat_coeffs(E,np.full_like(s,800.))
        for k,v in zip(Ks,[Kl,Kt,Hl,Ht,Re]): Ks[k].append(v[idx])
    for k in Ks: Ks[k]=np.array(Ks[k])
    np.savez('axi_coeffs.npz',t=t,M=M,h=h,aoa=aoa,x=np.array(st_x),s=s[idx],r=r[idx],**Ks)
    # radiative equilibrium
    def RE(K,H):
        return np.array([[brentq(lambda T:K[i,j]*(H[i,j]-cp*T)-eps*sig*T**4,100,5000) for j in range(K.shape[1])] for i in range(K.shape[0])])
    REl=RE(Ks['Kl'],Ks['Hl']); REt=RE(Ks['Kt'],Ks['Ht'])
    np.savez('axi_RE.npz',REl=REl,REt=REt)
    sel=list(range(0,len(t),120))+[len(t)-1]
    print('stations x(m):',st_x)
    print('Re_s (edge) at t=0 / t=200 s:',np.round(Ks['Re'][0]/1e6,2),np.round(Ks['Re'][400]/1e6,2))
    print('\nRadiative-equilibrium wall T, LAMINAR (K)')
    print(pd.DataFrame(np.round(REl[sel]),index=np.round(t[sel]),columns=st_x).to_string())
    print('\nRadiative-equilibrium wall T, TURBULENT (K)')
    print(pd.DataFrame(np.round(REt[sel]),index=np.round(t[sel]),columns=st_x).to_string())
    print('\nPeak q (kW/m2) lam:',np.round((Ks['Kl']*(Ks['Hl']-cp*REl)).max(0)/1e3,1))
    print('Peak q (kW/m2) turb:',np.round((Ks['Kt']*(Ks['Ht']-cp*REt)).max(0)/1e3,1))
