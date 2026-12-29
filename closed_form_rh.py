"""湿度軸を入れた閉形式。k_i = A_i exp(E_i x + B_i h), x = -1/(RT), h = RH [%]。
logit φ = a - ΔEa x - ΔB h(ΔB = B_2 - B_1)、ln κ ≈ b + E_κ x + B_κ h。
段階 1 は温度単独の場合と同じ(条件ごとの 2×2)。段階 2 は回帰子 (1, x, h) の重み付き回帰、(25 °C, 60 %RH) で予測。
厳密 6 パラメータ Fisher と突き合わせ、ASAP-5 でモンテカルロ検算。"""
import numpy as np
from scipy.optimize import least_squares
from closed_form import stage1
R = 8.314e-3; T0, RH0 = 25.0, 60.0; TREF, RHREF = 60.0, 60.0; MONTHS_Q = 36.0
def xT(T): return -1.0/(R*(T+273.15))
def rates(th, T, rh):
    dx = xT(T)-xT(TREF); dh = rh-RHREF
    return np.exp(th[0]+th[1]*dx+th[2]*dh), np.exp(th[3]+th[4]*dx+th[5]*dh)
def model(th, T, rh, t):
    k1,k2=rates(th,T,rh); kt=k1+k2; return k1/kt*(1-np.exp(-kt*t))
def phi(th,T,rh):
    k1,k2=rates(th,T,rh); return k1/(k1+k2)
def truth(phi0=0.30, tau95=12.0, Ea1=80.0, B1=0.04, dEa=0.0, dB=0.0):
    kt=3/tau95; k1=phi0*kt; k2=(1-phi0)*kt; dx=xT(TREF)-xT(T0); dh=RHREF-RH0
    return np.array([np.log(k1)+Ea1*dx+B1*dh, Ea1, B1, np.log(k2)+(Ea1+dEa)*dx+(B1+dB)*dh, Ea1+dEa, B1+dB])
def design(th, conds, kind='iso', tmax_tau=6.0, fixed=(0.5,1,2,3,6)):
    pts=[]
    for T,rh in conds:
        if kind=='iso':
            k1,k2=rates(th,T,rh); tau=1/(k1+k2); ts=[m*tau for m in (0.5,1,2,3,4,6) if m<=tmax_tau+1e-9]
        else: ts=list(fixed)
        pts+=[(T,rh,t) for t in ts]
    return pts
def sig(f0,cv,floor,phi0): return cv*f0+floor*phi0
def num_grad(fun, th, h=1e-6):
    g=np.zeros(len(th))
    for i in range(len(th)):
        d=np.zeros(len(th)); d[i]=h*max(1,abs(th[i])); g[i]=(fun(th+d)-fun(th-d))/(2*d[i])
    return g
def exact(th, pts, cv, floor, phi0):
    I=np.zeros((6,6))
    for T,rh,t in pts:
        J=num_grad(lambda p: model(p,T,rh,t), th); I+=np.outer(J,J)/sig(model(th,T,rh,t),cv,floor,phi0)**2
    gE=np.array([0,-1,0,0,1,0.]); gB=np.array([0,0,-1,0,0,1.]); gq=num_grad(lambda p: np.log(model(p,T0,RH0,MONTHS_Q)), th)
    hs={rh for _,rh,_ in pts}
    if len(hs)==1:
        # 湿度 1 水準: B1・B2 は切片と交絡して識別されない(ΔB も)。ΔEa は (ln A, E) の 4 パラメータで識別される。
        # ln Q はその湿度が保存湿度のときだけ識別される
        idx=[0,1,3,4]; I4=I[np.ix_(idx,idx)]
        if np.linalg.cond(I4)>1e13: return np.nan,np.nan,np.nan
        C4=np.linalg.inv(I4); seQ=np.sqrt(gq[idx]@C4@gq[idx]) if hs=={RH0} else np.nan
        return np.sqrt(gE[idx]@C4@gE[idx]), np.nan, seQ
    if np.linalg.cond(I)>1e13: return np.nan,np.nan,np.nan
    C=np.linalg.inv(I)
    return np.sqrt(gE@C@gE), np.sqrt(gB@C@gB), np.sqrt(gq@C@gq)
def wls(X, var_y, x0):
    W=np.diag(1/var_y); A=X.T@W@X
    if np.linalg.cond(A)>1e13: return None
    C=np.linalg.inv(A); h=W@X@C@x0          # 予測 = h·y
    return C, h, x0@C@x0
def closed(th, conds, pts, cv, floor, phi0, t_q=MONTHS_Q):
    by={}
    for T,rh,t in pts: by.setdefault((T,rh),[]).append(t)
    one_h=len({rh for _,rh in conds})==1     # 湿度 1 水準: 回帰子は (1, x)、ΔB は識別されない
    X=np.array([[1.0, xT(T)] if one_h else [1.0, xT(T), rh] for T,rh in conds]); x0=np.array([1.0, xT(T0)] if one_h else [1.0, xT(T0), RH0])
    vL=[];vk=[];cLk=[];ph=[]
    for T,rh in conds:
        k1,k2=rates(th,T,rh); kap=k1+k2; f=k1/kap; m=kap*np.asarray(by[(T,rh)],float)
        a,b,c=stage1(m,cv,floor*phi0/f); vL.append(a); vk.append(b); cLk.append(c); ph.append(f)
    vL,vk,cLk,ph=map(np.array,(vL,vk,cLk,ph))
    r=wls(X, vL/(1-ph)**2, x0)
    if r is None: return np.nan,np.nan,np.nan
    C,hphi,vlogit0=r; f0=phi(th,T0,RH0); var_lnphi0=(1-f0)**2*vlogit0
    _,hk,var_lnk0=wls(X, vk, x0)
    cov0=(1-f0)*np.sum(hphi*hk*cLk/(1-ph))
    u=sum(rates(th,T0,RH0))*t_q; g=u*np.exp(-u)/(1-np.exp(-u))
    seQ=np.sqrt(var_lnphi0+g*g*var_lnk0+2*g*cov0)
    if one_h: return np.sqrt(C[1,1]), np.nan, (seQ if conds[0][1]==RH0 else np.nan)
    return np.sqrt(C[1,1]), np.sqrt(C[2,2]), seQ
DES={'ICH-2x2 40/60 40/75 60/60 60/75':[(40,60),(40,75),(60,60),(60,75)],
     'ASAP-5 50/75 60/40 70/5 70/75 80/40':[(50,75),(60,40),(70,5),(70,75),(80,40)],
     'ASAP-5 + 40/75':[(50,75),(60,40),(70,5),(70,75),(80,40),(40,75)],
     'T のみ 40/50/60/70 @75':[(40,75),(50,75),(60,75),(70,75)],
     'T のみ 40/50/60/70 @60':[(40,60),(50,60),(60,60),(70,60)],
     '3x2 40/50/60 × 40/75':[(T,rh) for T in (40,50,60) for rh in (40,75)],
     '4x2 40/50/60/70 × 40/75':[(T,rh) for T in (40,50,60,70) for rh in (40,75)]}
def header(s): print("\n"+"="*112+"\n"+s+"\n"+"="*112)
if __name__=="__main__":
    cv,floor,phi0=0.10,0.02,0.30
    header("A. 設計 × (ΔEa, ΔB): 閉形式 / 厳密(cv 0.10、床 0.02、φ(25/60) 0.30、τ95 12、Ea1 80、B1 0.04、iso 格子 0.5–6τ)")
    for name,conds in DES.items():
        for dEa,dB in ((0,0),(20,0),(0,0.02),(20,0.02),(20,-0.02)):
            th=truth(phi0,12,80,0.04,dEa,dB); pts=design(th,conds,'iso')
            e=exact(th,pts,cv,floor,phi0); c=closed(th,conds,pts,cv,floor,phi0)
            fmt=lambda a,b: "   n/a     " if not np.isfinite(a) else f"{a:5.2f}/{b:5.2f}"
            print(f"{name:<36s} dEa={dEa:+3d} dB={dB:+.2f} | SE(dEa) {fmt(c[0],e[0])} | SE(dB) {'  n/a  ' if not np.isfinite(c[1]) else f'{c[1]:.4f}/{e[1]:.4f}'} | SE(lnQ) {fmt(c[2],e[2])} | φ(25/60)={phi(th,25,60):.3f} φ(40/75)={phi(th,40,75):.3f} φ(70/75)={phi(th,70,75):.3f}")
    header("B. 流用バイアス φ(T_b, RH_b)/φ(25, 60) = (1+r)/(1+r e^{ΔEa Δx + ΔB Δh})、r = 7/3")
    print("      " + " ".join(f"{'%d/%d'%c:>8s}" for c in ((40,75),(60,75),(60,40),(70,5),(40,60))))
    for dEa,dB in ((0,0.02),(0,-0.02),(20,0),(20,0.02),(20,-0.02),(-20,0.02)):
        th=truth(phi0,12,80,0.04,dEa,dB)
        print(f"dEa={dEa:+3d} dB={dB:+.2f} " + " ".join(f"{phi(th,T,rh)/phi(th,25,60):8.2f}" for T,rh in ((40,75),(60,75),(60,40),(70,5),(40,60))))
    header("C. モンテカルロ検算(ASAP-5 と ICH-2x2、dEa=+20 dB=+0.02、400 反復): SE vs SD、Wald 90 % の被覆")
    rng=np.random.default_rng(3)
    for name in ('ASAP-5 50/75 60/40 70/5 70/75 80/40','ICH-2x2 40/60 40/75 60/60 60/75','4x2 40/50/60/70 × 40/75'):
        conds=DES[name]; th=truth(phi0,12,80,0.04,20,0.02); pts=design(th,conds,'iso')
        f0=np.array([model(th,T,rh,t) for T,rh,t in pts]); s=np.array([sig(v,cv,floor,phi0) for v in f0])
        seE,seB,seQ=exact(th,pts,cv,floor,phi0); est=[]; cov=[0,0,0]
        for _ in range(400):
            y=f0+rng.normal(0,s)
            res=lambda p: (np.array([model(p,T,rh,t) for T,rh,t in pts])-y)/s
            p=least_squares(res, th*(1+rng.normal(0,0.05,6)), method='lm', max_nfev=6000).x
            dE=p[4]-p[1]; dBh=p[5]-p[2]; q=np.log(model(p,T0,RH0,MONTHS_Q)); est.append((dE,dBh,q))
            e2=exact(p,pts,cv,floor,phi0)
            for j,(v,tr) in enumerate(((dE,20),(dBh,0.02),(q,np.log(model(th,T0,RH0,MONTHS_Q))))):
                if np.isfinite(e2[j]) and abs(v-tr)<=1.645*e2[j]: cov[j]+=1
        est=np.array(est); ok=np.isfinite(est).all(1)&(est[:,2]>np.log(model(th,T0,RH0,MONTHS_Q))-2)
        print(f"{name:<36s} 破綻 {int((~ok).sum())}/400 | dEa: SE {seE:5.2f} SD {est[ok,0].std(ddof=1):5.2f} cov {cov[0]/400:.2f} | dB: SE {seB:.4f} SD {est[ok,1].std(ddof=1):.4f} cov {cov[1]/400:.2f} | lnQ: SE {seQ:.3f} SD {est[ok,2].std(ddof=1):.3f} cov {cov[2]/400:.2f}")
