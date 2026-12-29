"""N0(初期亜硝酸)が未知の場合。観測は L_i = N0 φ_i と κ_i のみ。
パラメータ θ = (ln N0, ln k1_ref, Ea1, ln k2_ref, Ea2)。ΔEa = 0 では ln N0 と φ の水準が分離せず Fisher は特異だが、
ΔEa と ln Q = ln N0 + ln φ25(+ 速度項)は推定可能(零空間に直交)。擬似逆行列で SE を出し、閉形式 2 つと突き合わせる。
閉形式 (b): ΔEa は ln L の x に対する傾き / (1-φ) — 検定には (1-φ) が要らない。
閉形式 (c): ln Q は ln L の x_25 への重み付き線形外挿(N0 既知の (6) の予測分散を (1-φ)² で割ったもの)。曲率バイアスは擬似真値で測る。"""
import numpy as np
from scipy.optimize import least_squares
from closed_form import stage1, wls_pred
from gonogo_c_break import xT, T0, MONTHS_Q, design as design4, truth as truth4, rates as rates4, model as model4
R=8.314e-3; TREF=60.0
def rates(th,T):
    dx=xT(T)-xT(TREF); return np.exp(th[1]+th[2]*dx), np.exp(th[3]+th[4]*dx)
def model(th,T,t):
    k1,k2=rates(th,T); kt=k1+k2; return np.exp(th[0])*k1/kt*(1-np.exp(-kt*t))
def phi(th,T):
    k1,k2=rates(th,T); return k1/(k1+k2)
def truth(phi25=0.30,tau95=12.0,Ea1=80.0,dEa=0.0,lnN0=0.0):
    return np.concatenate([[lnN0], truth4(phi25,tau95,Ea1,dEa)])
def sig(f0,cv,floor,phi25): return cv*f0+floor*phi25
def grad(fun,th,h=1e-6):
    g=np.zeros(len(th))
    for i in range(len(th)):
        d=np.zeros(len(th)); d[i]=h*max(1,abs(th[i])); g[i]=(fun(th+d)-fun(th-d))/(2*d[i])
    return g
def exact(th,pts,cv,floor,phi25,rcond=1e-9):
    I=np.zeros((5,5))
    for T,t in pts:
        J=grad(lambda p: model(p,T,t),th); I+=np.outer(J,J)/sig(model(th,T,t),cv,floor,phi25)**2
    w,U=np.linalg.eigh(I); rank=int(np.sum(w>rcond*w.max())); Ip=(U[:,w>rcond*w.max()]/w[w>rcond*w.max()])@U[:,w>rcond*w.max()].T
    null=U[:,w<=rcond*w.max()]
    gE=np.array([0,0,-1,0,1.]); gq=grad(lambda p: np.log(model(p,T0,MONTHS_Q)),th)
    estE=np.linalg.norm(null.T@gE) if null.size else 0.0; estQ=np.linalg.norm(null.T@gq) if null.size else 0.0
    return np.sqrt(gE@Ip@gE), np.sqrt(gq@Ip@gq), rank, estE, estQ, w.min()/w.max()
def closed_b_c(th,temps,pts,cv,floor,phi25):
    """(b) SE(ΔEa) = SE(傾き of ln L on x)/(1-φ̄)、(c) SE(ln Q) = 予測分散 of ln L at x25(頭打ち時)。重みは Var(ln L_i)"""
    by={}
    for T,t in pts: by.setdefault(T,[]).append(t)
    x=np.array([xT(T) for T in temps]); vL=[]; ph=[]
    for T in temps:
        k1,k2=rates(th,T); kap=k1+k2; f=k1/kap; m=kap*np.asarray(by[T],float)
        a,_,_=stage1(m,cv,floor*phi25/f); vL.append(a); ph.append(f)
    vL=np.array(vL); ph=np.array(ph)
    var_slope,h,var_pred,info=wls_pred(x,vL,xT(T0))
    w=1/vL; phibar=np.sum(w*ph)/np.sum(w)
    # 擬似真値: ln L の線形外挿(曲率バイアス)
    lnL=np.log([np.exp(th[0])*p for p in ph]); W=w/w.sum(); xb=(W*x).sum(); slope=np.sum(w*(x-xb)*(lnL-np.sum(W*lnL)))/np.sum(w*(x-xb)**2)
    pred=np.sum(W*lnL)+slope*(xT(T0)-xb); bias=pred-np.log(model(th,T0,MONTHS_Q))
    return np.sqrt(var_slope)/(1-phibar), np.sqrt(var_pred), bias, -slope/(1-phibar)
def header(s): print("\n"+"="*112+"\n"+s+"\n"+"="*112)
if __name__=="__main__":
    cv,floor,phi25=0.10,0.02,0.30
    header("A. N0 未知の厳密 Fisher(擬似逆)vs N0 既知(gonogo_c_break.ses)vs 閉形式 (b)(c)。iso 格子、cv 0.10、床 0.02")
    print("推定可能性 = 零空間へのグラジエントの射影ノルム(0 なら推定可能)。曲率バイアス = ln L の線形外挿の擬似真値 − 真の ln Q")
    for name,temps in (("iso4 40/50/60/70",(40,50,60,70)),("iso3 50/60/70",(50,60,70)),("iso3 40/50/60",(40,50,60)),("iso5 40/50/60/70/80",(40,50,60,70,80))):
        for dEa in (-20,-10,-5,0,5,10,20):
            th=truth(phi25,12,80,dEa); pts=design4(th[1:],temps,'iso')
            seE,seQ,rank,eE,eQ,cnd=exact(th,pts,cv,floor,phi25)
            from gonogo_c_break import ses
            kE,kQ=ses(th[1:],pts,cv,floor,phi25)
            bE,bQ,bias,slope_est=closed_b_c(th,temps,pts,cv,floor,phi25)
            print(f"{name:<22s} dEa={dEa:+3d} rank={rank} 推定可能性 {eE:.0e}/{eQ:.0e} | SE(dEa) N0未知 {seE:6.2f} 既知 {kE:5.2f} 閉(b) {bE:5.2f} | SE(lnQ) N0未知 {seQ:.3f} 既知 {kQ:.3f} 閉(c) {bQ:.3f} 曲率バイアス {bias:+.3f} | (b) の擬似真値 ΔEa {slope_est:+.1f}")
    header("B. φ25 を振る(iso4、ΔEa = +20):(1-φ) が大きいほど N0 未知の損失は小さいはず")
    for p25 in (0.05,0.10,0.30,0.50,0.80):
        th=truth(p25,12,80,20); pts=design4(th[1:],(40,50,60,70),'iso')
        seE,seQ,rank,eE,eQ,cnd=exact(th,pts,cv,floor,p25); kE,kQ=ses(th[1:],pts,cv,floor,p25); bE,bQ,bias,_=closed_b_c(th,(40,50,60,70),pts,cv,floor,p25)
        print(f"φ25={p25:.2f} | SE(dEa) N0未知 {seE:6.2f} 既知 {kE:5.2f} 閉(b) {bE:5.2f} | SE(lnQ) N0未知 {seQ:.3f} 既知 {kQ:.3f} 閉(c) {bQ:.3f} 曲率バイアス {bias:+.3f}")
    header("C. モンテカルロ(iso4、400 反復、5 パラメータ NLS): ΔEa と ln Q の SD、ΔEa = 0 では (ln N0, a) が不定でも両者は安定か")
    rng=np.random.default_rng(11)
    for dEa in (0,20):
        th=truth(phi25,12,80,dEa); pts=design4(th[1:],(40,50,60,70),'iso')
        f0=np.array([model(th,T,t) for T,t in pts]); s=np.array([sig(v,cv,floor,phi25) for v in f0])
        seE,seQ,*_=exact(th,pts,cv,floor,phi25); est=[]
        for _ in range(400):
            y=f0+rng.normal(0,s)
            res=lambda p: (np.array([model(p,T,t) for T,t in pts])-y)/s
            p=least_squares(res, th+rng.normal(0,0.05,5)*np.maximum(1,abs(th)), method='trf', max_nfev=8000).x
            est.append((p[4]-p[2], np.log(model(p,T0,MONTHS_Q)), p[0]))
        est=np.array(est); ok=np.isfinite(est).all(1)
        print(f"dEa={dEa:+3d} | dEa: SE {seE:5.2f} SD {est[ok,0].std(ddof=1):5.2f} bias {est[ok,0].mean()-dEa:+5.2f} | lnQ: SE {seQ:.3f} SD {est[ok,1].std(ddof=1):.3f} bias {est[ok,1].mean()-np.log(model(th,T0,MONTHS_Q)):+.3f} | ln N0 の SD {est[ok,2].std(ddof=1):.2f}(不定なら大)")
    # D 節は 09-22 の出力にはあったがコミット時にスクリプトから抜けていた(10-10 に復元、出力は旧版と一致)
    header("D. 曲率バイアスの閉形式 (10): bias ≈ ½ φ̄(1-φ̄) ΔEa² (ℓ² − s²)、s² = 重み付き分散 Σ W (x_i − x̄)²(iso 格子、cv 0.10、床 0.02)")
    for name,temps in (("iso4 40/50/60/70",(40,50,60,70)),("iso3 50/60/70",(50,60,70)),("iso5 40-80",(40,50,60,70,80))):
        for dEa in (-20,-10,10,20):
            th=truth(phi25,12,80,dEa); pts=design4(th[1:],temps,'iso')
            by={}
            for T,t in pts: by.setdefault(T,[]).append(t)
            x=np.array([xT(T) for T in temps]); vL=[]; ph=[]
            for T in temps:
                k1,k2=rates(th,T); kap=k1+k2; f=k1/kap; m=kap*np.asarray(by[T],float)
                a,_,_=stage1(m,cv,floor*phi25/f); vL.append(a); ph.append(f)
            w=1/np.array(vL); W=w/w.sum(); ph=np.array(ph); pb=(W*ph).sum(); xb=(W*x).sum()
            l2=(xT(T0)-xb)**2; s2=(W*(x-xb)**2).sum(); cf=0.5*pb*(1-pb)*dEa**2*(l2-s2)
            _,_,bias,_=closed_b_c(th,temps,pts,cv,floor,phi25)
            print(f"{name:<18s} dEa={dEa:+3d} φ̄={pb:.3f} ℓ²={l2:.2e} s²={s2:.2e} | 閉形式 (10) {cf:+.3f}  擬似真値 {bias:+.3f}")
