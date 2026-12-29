"""補題 1 と定理 1(本文 §4.2)の数値検算。
(1) 補題 1: 生成 1 経路 + 損失 m 経路で ln φ は x = -1/RT について凹(2 階微分 = Var_gen(E) − Var_all(E) ≤ 0)。乱数系で総当たり。
(2) 反例: 生成 2 経路なら凹性は破れうる(構成例と乱数探索)。
(3) 定理 1: 凹関数 f の点列に正の重みで直線を当て、データ範囲の外側 x0 で評価すると L(x0) ≥ f(x0)(厳密)。乱数の凹関数・設計・重みで総当たり。
(4) 2 次元(x, h)への拡張は証明していない → 乱数設計で符号を調べるだけ(反例が出れば記録)。"""
import numpy as np
rng=np.random.default_rng(2026)
R=8.314e-3
def x_of(T): return -1/(R*(T+273.15))
# ---------- (1)(2): 凹性 ----------
def d2_lnphi(Egen,Agen,Eloss,Aloss,x):
    """ln φ = ln Σgen − ln Σall の 2 階微分 = Var_gen(E) − Var_all(E)(重みは A e^{E x})"""
    wg=Agen*np.exp(Egen*x); wl=Aloss*np.exp(Eloss*x)
    Eall=np.concatenate([Egen,Eloss]); wall=np.concatenate([wg,wl])
    var=lambda E,w: np.sum(w*E**2)/w.sum()-(np.sum(w*E)/w.sum())**2
    return var(Egen,wg)-var(Eall,wall)
xs=np.linspace(x_of(5),x_of(90),25)
worst=-np.inf
for _ in range(20000):
    m=rng.integers(1,6); Eloss=rng.uniform(20,200,m); Aloss=rng.lognormal(0,2,m)
    Egen=np.array([rng.uniform(20,200)]); Agen=np.array([rng.lognormal(0,2)])
    worst=max(worst,max(d2_lnphi(Egen,Agen,Eloss,Aloss,x) for x in xs))
print(f"(1) 補題 1: 生成 1 経路・損失 1–5 経路、20000 系 × 25 温度で max ∂²lnφ/∂x² = {worst:.3e}(≤ 0 なら凹)")
# 構成例の反例: 生成 E = 60, 140(等重み @60 °C)、損失 E = 100、φ(60 °C) = 0.3
x0=x_of(60); Egen=np.array([60.,140.]); Agen=np.exp(-Egen*x0)*0.5*0.3; Eloss=np.array([100.]); Aloss=np.exp(-Eloss*x0)*0.7
print(f"(2) 反例(生成 2 経路 E=60/140 等重み、損失 E=100、φ=0.3 @60 °C): ∂²lnφ/∂x² @60 °C = {d2_lnphi(Egen,Agen,Eloss,Aloss,x0):+.1f}(= Var_gen 1600 − Var_all 480 > 0 = 凸)")
cnt=0
for _ in range(20000):
    Egen=rng.uniform(20,200,2); Agen=rng.lognormal(0,2,2); Eloss=rng.uniform(20,200,rng.integers(1,4)); Aloss=rng.lognormal(0,2,len(Eloss))
    if max(d2_lnphi(Egen,Agen,Eloss,Aloss,x) for x in xs)>1e-9: cnt+=1
print(f"    乱数探索: 生成 2 経路の 20000 系のうち {cnt} 系({cnt/200:.1f} %)で凹性が破れる温度がある")
# ---------- (3): 定理 1 の総当たり(1 次元) ----------
def wls_line(x,y,w):
    W=w.sum(); xb=(w*x).sum()/W; yb=(w*y).sum()/W; b=(w*(x-xb)*(y-yb)).sum()/(w*(x-xb)**2).sum(); return lambda t: yb+b*(t-xb)
worst=np.inf; n_tr=20000
for _ in range(n_tr):
    kind=rng.integers(0,3)
    if kind==0:   # ロジスティック(paper-D の族)
        a=rng.uniform(-3,3); d=rng.uniform(-80,80); f=lambda t: -np.log1p(np.exp(-a+d*t))
    elif kind==1: # 一般の凹: −Σ c_j e^{s_j t}(c_j>0) + 線形
        c=rng.lognormal(0,1,3); sgn=rng.uniform(-50,50,3); lin=rng.uniform(-30,30); f=lambda t: -np.sum(c*np.exp(sgn*(t-x_of(60))))+lin*t
    else:         # 凹な折れ線の和(区分線形)
        kn=np.sort(rng.uniform(x_of(5),x_of(90),4)); sl=np.sort(rng.uniform(-60,60,5))[::-1]
        f=lambda t,kn=kn,sl=sl: sl[0]*t-np.sum(np.diff(sl)*np.maximum(t-kn,0))*(-1)*(-1)  # 傾きが減る = 凹
        # 上式: 傾き sl[0] から各節点で (sl[j]-sl[j+1]) だけ減る
        f=lambda t,kn=kn,sl=sl: sl[0]*t+np.sum((sl[1:]-sl[:-1])*np.maximum(t-kn,0))
    n=rng.integers(2,8); xd=np.sort(rng.uniform(x_of(5),x_of(90),n)); w=rng.lognormal(0,1,n)
    L=wls_line(xd,np.array([f(t) for t in xd]),w)
    for t0 in (xd.min()-rng.uniform(0,0.02), xd.max()+rng.uniform(0,0.02)):
        worst=min(worst,L(t0)-f(t0))
print(f"(3) 定理 1(1 次元): 凹関数 3 族 × 乱数設計(2–7 点、対数正規重み)× 外側 2 点、{n_tr} 試行で min[L(x0) − f(x0)] = {worst:+.3e}(≥ 0 なら保守側)")
# ---------- (4): 2 次元(x, h)の平面当てはめ ----------
def wls_plane(X,y,w):
    W=np.diag(w); C=np.linalg.inv(X.T@W@X); b=C@X.T@W@y; return lambda z: np.array([1,*z])@b
worst2=np.inf; neg=0; n2=20000
for _ in range(n2):
    a=rng.uniform(-3,3); dE=rng.uniform(-80,80); dB=rng.uniform(-0.05,0.05)
    f=lambda x,h: -np.log1p(np.exp(-a+dE*x+dB*h))          # logit φ = a − ΔEa x − ΔB h 型(凹)
    n=rng.integers(3,9); xd=rng.uniform(x_of(30),x_of(90),n); hd=rng.uniform(5,75,n); w=rng.lognormal(0,1,n)
    X=np.column_stack([np.ones(n),xd,hd]); 
    if np.linalg.cond(X.T@np.diag(w)@X)>1e12: continue
    P=wls_plane(X,np.array([f(x,h) for x,h in zip(xd,hd)]),w)
    z0=(x_of(25),60.0)                                      # 25 °C / 60 %RH(x は全点より小さい = 外側)
    d=P(z0)-f(*z0); worst2=min(worst2,d); neg+= d<-1e-12
print(f"(4) 2 次元(平面当てはめ、x_25 は全データより外側、h_25 = 60 はデータ範囲内): {n2} 試行で min = {worst2:+.3e}、負になった回数 {neg}")
# ---------- (5): 2 次元の失敗は 2 次の判定式 (uᵀℓ)² ≥ uᵀ S u で説明できるか、湿度を目標値に固定すれば 1 次元定理に戻るか ----------
rng=np.random.default_rng(7); agree=0; tot=0; worst_fixed=np.inf; n5=20000
for _ in range(n5):
    a=rng.uniform(-3,3); dE=rng.uniform(-80,80); dB=rng.uniform(-0.05,0.05); u=np.array([dE,dB])
    f=lambda x,h: -np.log1p(np.exp(-a+dE*x+dB*h))
    n=rng.integers(3,9); xd=rng.uniform(x_of(30),x_of(90),n); hd=rng.uniform(5,75,n); w=rng.lognormal(0,1,n)
    X=np.column_stack([np.ones(n),xd,hd]); W=w/w.sum()
    if np.linalg.cond(X.T@np.diag(w)@X)>1e12: continue
    z0=np.array([x_of(25),60.0]); zb=np.array([(W*xd).sum(),(W*hd).sum()]); l=z0-zb
    Z=np.column_stack([xd,hd])-zb; S=(Z*W[:,None]).T@Z
    pred=wls_plane(X,np.array([f(x,h) for x,h in zip(xd,hd)]),w)(z0)-f(*z0)
    crit=(u@l)**2-u@S@u
    tot+=1; agree+= (pred>=-1e-12)==(crit>=0)
    # 湿度を 60 % に固定した設計(1 次元に退化): 定理 1 が効くはず
    X1=np.column_stack([np.ones(n),xd]); L1=wls_line(xd,np.array([f(x,60.0) for x in xd]),w)
    worst_fixed=min(worst_fixed,L1(x_of(25))-f(x_of(25),60.0))
print(f"(5) 2 次元の符号と 2 次判定式 (uᵀℓ)² − uᵀSu の符号の一致率: {agree/tot:.3f}({tot} 試行)。湿度を 60 % に固定した設計では min[L − f] = {worst_fixed:+.3e}(1 次元定理どおり ≥ 0)")
