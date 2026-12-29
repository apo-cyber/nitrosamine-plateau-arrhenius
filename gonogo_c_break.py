"""gonogo_c の崩し(ideas/README.md ルール 5)。
並列一次競合モデル P(t) = N0·φ·(1 - exp(-k_tot t)), φ = k1/(k1+k2) について
 (i) 対照 = ΔEa = 0 の行、および「頭打ち一定」の一速度モデル(業界モデル)を同じデータに当てた擬似真値
 (ii) 既定値を 1 つずつ振る: φ(25)、τ95、CV/床、Ea1、格子の頭打ち未達、流用温度、反復数
 (iii) delta 法(Fisher)をモンテカルロで検算(SD・被覆)
単位: kJ/mol, month。パラメータは 60 °C 中心の (ln k1_ref, Ea1, ln k2_ref, Ea2)。"""
import numpy as np, sys, time
from scipy.optimize import least_squares
R = 8.314e-3; T0 = 25.0; TREF = 60.0; MONTHS_Q = 36.0
def xT(T): return -1.0/(R*(T+273.15))
def rates(th, T):
    dx = xT(T)-xT(TREF)
    return np.exp(th[0]+th[1]*dx), np.exp(th[2]+th[3]*dx)
def model(th, T, t):
    k1,k2 = rates(th,T); kt=k1+k2
    return k1/kt*(1-np.exp(-kt*t))
def phi(th,T):
    k1,k2=rates(th,T); return k1/(k1+k2)
def truth(phi25=0.30, tau95=12.0, Ea1=80.0, dEa=0.0):
    kt=3.0/tau95; k1=phi25*kt; k2=(1-phi25)*kt; dx=xT(TREF)-xT(T0)
    return np.array([np.log(k1)+Ea1*dx, Ea1, np.log(k2)+(Ea1+dEa)*dx, Ea1+dEa])
def design(th, temps, kind='iso', tmax_tau=6.0, fixed=(1,2,3,6)):
    """(T, t) の配列。iso: 各温度で k_tot に合わせた 0.5..6 τ の格子(tmax_tau で打ち切り)。fixed: 暦月固定"""
    pts=[]
    for T in temps:
        if kind=='iso':
            k1,k2=rates(th,T); tau=1/(k1+k2)
            ts=[m*tau for m in (0.5,1,2,3,4,6) if m<=tmax_tau+1e-9]
        else: ts=list(fixed)
        pts += [(T,t) for t in ts]
    return pts
def sigma_of(f0, cv, floor, phi25): return cv*f0 + floor*phi25
def jac(th, T, t, h=1e-6):
    J=np.zeros(4)
    for i in range(4):
        d=np.zeros(4); d[i]=h*max(1,abs(th[i])); J[i]=(model(th+d,T,t)-model(th-d,T,t))/(2*d[i])
    return J
def fisher(th, pts, cv, floor, phi25, reps=1):
    I=np.zeros((4,4))
    for T,t in pts:
        f0=model(th,T,t); J=jac(th,T,t); I+=reps*np.outer(J,J)/sigma_of(f0,cv,floor,phi25)**2
    return I
def lnQ(th): return np.log(model(th,T0,MONTHS_Q))
def grad(fun, th, h=1e-6):
    g=np.zeros(4)
    for i in range(4):
        d=np.zeros(4); d[i]=h*max(1,abs(th[i])); g[i]=(fun(th+d)-fun(th-d))/(2*d[i])
    return g
def ses(th, pts, cv, floor, phi25, reps=1):
    I=fisher(th,pts,cv,floor,phi25,reps)
    if np.linalg.cond(I)>1e12: return np.nan, np.nan
    C=np.linalg.inv(I); g=np.array([0,-1,0,1.]); gq=grad(lnQ,th)
    return np.sqrt(g@C@g), np.sqrt(gq@C@gq)
# ---- 一速度モデル(業界モデル): P = C0 (1 - exp(-k(T) t)), k Arrhenius, C0 共通 ----
def onerate(p, T, t):
    C0, lnk, Ea = p; k=np.exp(lnk+Ea*(xT(T)-xT(TREF))); return C0*(1-np.exp(-k*t))
def onerate_pseudo(th, pts, cv, floor, phi25):
    """雑音なしの期待値に一速度モデルを重み付き最小二乗で当てた擬似真値 → Q(25 °C, 36 mo) の比"""
    y=np.array([model(th,T,t) for T,t in pts]); w=1/np.array([sigma_of(v,cv,floor,phi25) for v in y])
    Tt=np.array(pts)
    res=lambda p: (onerate(p,Tt[:,0],Tt[:,1])-y)*w
    p0=[phi(th,60.0), np.log(sum(rates(th,60.0))), th[1]]
    fit=least_squares(res,p0,method='lm')
    J=fit.jac; cond=np.linalg.cond(J.T@J) if J.shape[0]>=3 else np.inf
    Qhat=onerate(fit.x,T0,MONTHS_Q)
    if cond>1e10 or not np.isfinite(Qhat): return np.nan, fit.x[0]   # 速度が識別できない(頭打ち点のみ / 温度 1 点)
    return Qhat/model(th,T0,MONTHS_Q), fit.x[0]
def montecarlo(th, pts, cv, floor, phi25, nrep=500, seed=1):
    rng=np.random.default_rng(seed); Tt=np.array(pts)
    f0=np.array([model(th,T,t) for T,t in pts]); sig=np.array([sigma_of(v,cv,floor,phi25) for v in f0])
    se_d,se_q=ses(th,pts,cv,floor,phi25); dtrue=th[3]-th[1]; qtrue=lnQ(th)
    d_hat=[]; q_hat=[]; cov_d=0; cov_q=0; fails=0; one=[]
    for r in range(nrep):
        y=f0+rng.normal(0,sig)
        res=lambda p: (np.array([model(p,T,t) for T,t in pts])-y)/sig
        p0=th*(1+rng.normal(0,0.05,4))
        try:
            fit=least_squares(res,p0,method='lm',max_nfev=4000); p=fit.x
            if not fit.success or not np.all(np.isfinite(p)): fails+=1; continue
        except Exception: fails+=1; continue
        d=p[3]-p[1]; q=lnQ(p); d_hat.append(d); q_hat.append(q)
        # Wald 90 % の被覆(推定点での SE)
        sd,sq=ses(p,pts,cv,floor,phi25)
        if np.isfinite(sd) and abs(d-dtrue)<=1.645*sd: cov_d+=1
        if np.isfinite(sq) and abs(q-qtrue)<=1.645*sq: cov_q+=1
        # 一速度モデルを同じデータに
        r1=lambda p1: (onerate(p1,Tt[:,0],Tt[:,1])-y)/sig
        f1=least_squares(r1,[phi(th,60.0),np.log(sum(rates(th,60.0))),th[1]],method='lm'); one.append(np.log(onerate(f1.x,T0,MONTHS_Q))-qtrue)
    d_hat=np.array(d_hat); q_hat=np.array(q_hat); one=np.array(one); n=len(d_hat)
    dq=q_hat-qtrue; blow=int(np.sum(~np.isfinite(dq)|(dq<-2))); ok=np.isfinite(dq)&(dq>=-2)
    q5,q50,q95=np.nanpercentile(np.where(np.isfinite(dq),dq,-9),[5,50,95])
    one_ok=np.isfinite(one)&(one>-2)
    return dict(n=n,fails=fails,se_d=se_d,sd_d=d_hat.std(ddof=1),bias_d=d_hat.mean()-dtrue,cov_d=cov_d/n,
                se_q=se_q,sd_q=dq[ok].std(ddof=1),bias_q=dq[ok].mean(),cov_q=cov_q/n,blow=blow,q5=q5,q50=q50,q95=q95,
                one_bias=one[one_ok].mean(),one_sd=one[one_ok].std(ddof=1),one_blow=int(np.sum(~one_ok)))

BASE=dict(phi25=0.30,tau95=12.0,Ea1=80.0,cv=0.10,floor=0.02)
DESIGNS={'iso4 40/50/60/70':((40,50,60,70),'iso'),'iso3 50/60/70':((50,60,70),'iso'),
         'fixed4 40-70 ×0.5/1/2/3/6mo':((40,50,60,70),'fixed'),'ich40 ×1/2/3/6mo':((40,),'fixed'),
         'ich3 25/30/40 ×1/2/3/6mo':((25,30,40),'fixed')}
def row(label, th, temps, kind, cv, floor, phi25, reps=1, tmax=6.0, fixed=(1,2,3,6)):
    pts=design(th,temps,kind,tmax,fixed); sd,sq=ses(th,pts,cv,floor,phi25,reps)
    ratio,C0=onerate_pseudo(th,pts,cv,floor,phi25)
    print(f"{label:<44s} n={len(pts)*reps:3d} SE(dEa)={sd:6.2f} SE(lnQ)={sq:6.3f} | 一速度 Q̂/Q={ratio:5.2f} C0={C0:.3f} φ25={phi(th,25):.3f} φ60={phi(th,60):.3f}")
    return sd,sq,ratio
def header(s): print("\n"+"="*100+"\n"+s+"\n"+"="*100)
FIX = dict(kind='fixed')
if __name__ == "__main__":
    header("0. 対照と基準: 設計 × ΔEa ∈ {-20, 0, +20}(0 が対照)。一速度 Q̂/Q = 業界モデル(C0 共通)を同じ期待値に当てたときの 36 か月 @25 °C の比")
    for name,(temps,kind) in DESIGNS.items():
        for dEa in (-20,0,20):
            th=truth(BASE['phi25'],BASE['tau95'],BASE['Ea1'],dEa)
            fixed=(0.5,1,2,3,6) if name.startswith('fixed4') else (1,2,3,6)
            row(f"{name} dEa={dEa:+d}",th,temps,kind,BASE['cv'],BASE['floor'],BASE['phi25'],fixed=fixed)
    header("1. φ(25) を振る(iso4、ΔEa = +20 と 0)")
    for p25 in (0.05,0.10,0.30,0.50,0.80):
        for dEa in (0,20):
            th=truth(p25,BASE['tau95'],BASE['Ea1'],dEa); row(f"φ25={p25:.2f} dEa={dEa:+d}",th,(40,50,60,70),'iso',BASE['cv'],BASE['floor'],p25)
    header("2. τ95(25 °C で 95 % 到達)を振る。iso 格子は k_tot に追従するので SE は不変のはず、fixed 格子は変わる。τ95 > 36 なら Q36 は頭打ち未達")
    for tau in (6,12,24,36,72):
        th=truth(BASE['phi25'],tau,BASE['Ea1'],20)
        row(f"τ95={tau:3d} iso4 dEa=+20",th,(40,50,60,70),'iso',BASE['cv'],BASE['floor'],BASE['phi25'])
        row(f"τ95={tau:3d} fixed4 dEa=+20",th,(40,50,60,70),'fixed',BASE['cv'],BASE['floor'],BASE['phi25'],fixed=(0.5,1,2,3,6))
        print(f"      36 か月 @25 °C の到達率 = {1-np.exp(-3/tau*36):.3f}")
    header("3. 雑音: CV × 床(iso4、ΔEa = +20)")
    for cv in (0.05,0.10,0.20):
        for fl in (0.0,0.02,0.05):
            th=truth(BASE['phi25'],BASE['tau95'],BASE['Ea1'],20); row(f"cv={cv:.2f} floor={fl:.2f}",th,(40,50,60,70),'iso',cv,fl,BASE['phi25'])
    header("4. Ea1 を振る(iso4 と fixed4、ΔEa = +20)")
    for Ea1 in (60,80,110):
        th=truth(BASE['phi25'],BASE['tau95'],Ea1,20)
        row(f"Ea1={Ea1} iso4",th,(40,50,60,70),'iso',BASE['cv'],BASE['floor'],BASE['phi25'])
        row(f"Ea1={Ea1} fixed4",th,(40,50,60,70),'fixed',BASE['cv'],BASE['floor'],BASE['phi25'],fixed=(0.5,1,2,3,6))
    header("5. 格子が頭打ちに達しない(iso4 を tmax = 1τ/2τ/3τ/6τ で打ち切り、ΔEa = +20)。1τ = 63 %、2τ = 86 %、3τ = 95 %")
    for tmax in (1,2,3,6):
        th=truth(BASE['phi25'],BASE['tau95'],BASE['Ea1'],20); row(f"tmax={tmax}τ",th,(40,50,60,70),'iso',BASE['cv'],BASE['floor'],BASE['phi25'],tmax=tmax)
    header("6. 反復数(各時点 1 vs 3、iso4、ΔEa = +20)")
    for reps in (1,3):
        th=truth(BASE['phi25'],BASE['tau95'],BASE['Ea1'],20); row(f"reps={reps}",th,(40,50,60,70),'iso',BASE['cv'],BASE['floor'],BASE['phi25'],reps=reps)
    header("7. 流用温度: 「頭打ち一定」で φ(Tb) を 25 °C に流用したときの比 φ(Tb)/φ(25)(ΔEa ∈ ±10, ±20, ±30)")
    print(f"{'dEa':>5s} " + " ".join(f"Tb={Tb:>3d}" for Tb in (40,50,55,60,70)))
    for dEa in (-30,-20,-10,10,20,30):
        th=truth(BASE['phi25'],BASE['tau95'],BASE['Ea1'],dEa)
        print(f"{dEa:+5d} " + " ".join(f"{phi(th,Tb)/phi(th,25):6.2f}" for Tb in (40,50,55,60,70)))
    header("8. モンテカルロ検算(delta 法の SE vs 推定量の SD、Wald 90 % の被覆、一速度モデルの ln Q バイアス)")
    t0=time.time()
    print("SD* と bias は破綻(ln Q̂ - ln Q < -2)を除いた値。破綻数を別に数える。")
    for name,temps,kind,fixed in (('iso4',(40,50,60,70),'iso',None),('iso3',(50,60,70),'iso',None),('fixed4',(40,50,60,70),'fixed',(0.5,1,2,3,6)),
                                  ('fixed4+早期',(40,50,60,70),'fixed',(0.25,0.5,1,2,3,6)),('fixed4+早期2',(40,50,60,70),'fixed',(0.1,0.25,0.5,1,2,3,6)),('ich3',(25,30,40),'fixed',(1,2,3,6))):
        for dEa in (0,20):
            th=truth(BASE['phi25'],BASE['tau95'],BASE['Ea1'],dEa)
            pts=design(th,temps,kind,6.0,fixed or (1,2,3,6))
            m=montecarlo(th,pts,BASE['cv'],BASE['floor'],BASE['phi25'],nrep=400,seed=7)
            print(f"{name:8s} dEa={dEa:+3d} n={m['n']} | dEa: SE {m['se_d']:5.2f} SD {m['sd_d']:5.2f} bias {m['bias_d']:+5.2f} cov90 {m['cov_d']:.2f} | lnQ: SE {m['se_q']:.3f} SD* {m['sd_q']:.3f} cov90 {m['cov_q']:.2f} 5/50/95% {m['q5']:+.2f}/{m['q50']:+.2f}/{m['q95']:+.2f} 破綻(Q̂<e^-2 Q) {m['blow']:3d}/{m['n']} | 一速度 lnQ bias {m['one_bias']:+.3f} 破綻 {m['one_blow']}")
    print(f"(MC {time.time()-t0:.0f} s)")
