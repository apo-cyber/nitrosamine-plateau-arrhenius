"""命題 1(本文 §3.1): iso 設計で二段階推定の分散が厳密 Fisher と一致した理由。
(1) 連鎖律 I(θ) = Σ_i J_iᵀ M_i J_i(M_i = 条件 i の (ln L, ln κ) の 2×2 Fisher、J_i = ∂(ln L_i, ln κ_i)/∂θ)が数値 Fisher と一致するか(恒等式の確認)。
(2) 比例条件: M_i = s_i M(すべての i で 2×2 が比例)が iso 設計で成り立ち、fixed 設計で破れるか。
(3) 効率: 別々の重み付き回帰(closed_form.closed)/ 厳密 の比を、ΔEa と床雑音を振って確認。κ 側の曲率情報(ΔEa² のオーダー)の寄与を見る。"""
import numpy as np
from gonogo_c_break import rates, truth, design, fisher, ses, xT, T0, MONTHS_Q, sigma_of
from closed_form import stage1, closed, by_T
def eta(th,T):
    k1,k2=rates(th,T); return np.array([np.log(k1/(k1+k2)), np.log(k1+k2)])   # (ln φ, ln κ);  ln L = ln N0 + ln φ, N0=1
def J_eta(th,T,h=1e-6):
    J=np.zeros((2,4))
    for i in range(4):
        d=np.zeros(4); d[i]=h*max(1,abs(th[i])); J[:,i]=(eta(th+d,T)-eta(th-d,T))/(2*d[i])
    return J
def M_of(th,T,ts,cv,floor,phi25):
    k1,k2=rates(th,T); kap=k1+k2; f=k1/kap; m=kap*np.asarray(ts,float)
    vL,vk,c=stage1(m,cv,floor*phi25/f); C=np.array([[vL,c],[c,vk]]); return np.linalg.inv(C)
def chain(th,temps,pts_by_T,cv,floor,phi25):
    I=np.zeros((4,4))
    for T in temps:
        M=M_of(th,T,pts_by_T[T],cv,floor,phi25); J=J_eta(th,T); I+=J.T@M@J
    return I
def header(s): print("\n"+"="*100+"\n"+s+"\n"+"="*100)
if __name__=="__main__":
    cv,floor,phi25=0.10,0.02,0.30
    header("(1) 連鎖律の恒等式: ||I_num − Σ Jᵀ M J|| / ||I_num||")
    for name,temps,kind,fixed in (("iso4",(40,50,60,70),'iso',None),("fixed4",(40,50,60,70),'fixed',(0.5,1,2,3,6)),("ich3",(25,30,40),'fixed',(1,2,3,6))):
        for dEa in (0,20,60):
            th=truth(phi25,12,80,dEa); pts=design(th,temps,kind,6.0,fixed or (1,2,3,6))
            I_num=fisher(th,pts,cv,floor,phi25); I_ch=chain(th,temps,by_T(pts),cv,floor,phi25)
            print(f"  {name:7s} dEa={dEa:+3d}: 相対差 {np.linalg.norm(I_num-I_ch)/np.linalg.norm(I_num):.1e}")
    header("(2) 比例条件 M_i = s_i M: 各条件の M_i を M_1 で割った固有値比(1 に近いほど比例)、床 0 と 0.02")
    for fl in (0.0,0.02):
        for name,temps,kind,fixed in (("iso4",(40,50,60,70),'iso',None),("fixed4",(40,50,60,70),'fixed',(0.5,1,2,3,6))):
            th=truth(phi25,12,80,20); pts=design(th,temps,kind,6.0,fixed or (1,2,3,6)); by=by_T(pts)
            M1=M_of(th,temps[0],by[temps[0]],cv,fl,phi25); out=[]
            for T in temps[1:]:
                Mi=M_of(th,T,by[T],cv,fl,phi25); ev=np.linalg.eigvals(np.linalg.solve(M1,Mi)).real; out.append(f"{T}°C: {ev.min():.3f}/{ev.max():.3f}")
            print(f"  床 {fl:.2f} {name:7s} | "+"  ".join(out))
    header("(3) 効率: 別々の回帰(二段階)/ 厳密 の SE 比。κ 側の曲率情報は ΔEa² で増えるので、ΔEa を 0/20/60/100 に振る")
    for fl in (0.0,0.02):
        for name,temps,kind,fixed in (("iso4",(40,50,60,70),'iso',None),("iso3",(50,60,70),'iso',None),("fixed4",(40,50,60,70),'fixed',(0.5,1,2,3,6))):
            row=[]
            for dEa in (0,20,60,100):
                th=truth(phi25,12,80,dEa); pts=design(th,temps,kind,6.0,fixed or (1,2,3,6))
                sd_ex,sq_ex=ses(th,pts,cv,fl,phi25); sd_cl,sq_cl,_=closed(th,temps,by_T(pts),cv,fl,phi25)
                row.append(f"dEa={dEa:3d}: {sd_cl/sd_ex:.4f}/{sq_cl/sq_ex:.4f}")
            print(f"  床 {fl:.2f} {name:7s} | "+"  ".join(row))
    header("(4) κ 側を厳密な非線形写像で当てた GLS(= 連鎖律の Fisher、構成上効率的)との差は、別々の回帰では ln κ を直線とみなす近似と 2×2 の非対角無視の 2 つ。iso・床 0 で両者が消える理由 = SUR の同一回帰子 + 比例分散")
    th=truth(phi25,12,80,20); pts=design(th,(40,50,60,70),'iso'); by=by_T(pts)
    Ms=[M_of(th,T,by[T],cv,0.0,phi25) for T in (40,50,60,70)]
    print("  iso4 床 0 の M_i(全条件): 最大相対差 = %.2e(完全に同一)" % max(np.linalg.norm(M-Ms[0])/np.linalg.norm(Ms[0]) for M in Ms[1:]))
    header("(5) 訂正(09-23): 段階 2 が回帰するのは (logit φ, ln κ)。頭打ちの行が 1/(1-φ_i) 倍されるので、M_i が (ln L, ln κ) で同一でも (logit φ, ln κ) では比例しない。"
           "別々の WLS と積み上げ GLS(同一回帰子 [1, x]、κ も直線)の SE(ΔEa) を比べる(iso4、床 0)")
    X = np.array([[1, xT(T) - xT(60)] for T in (40, 50, 60, 70)])
    for dEa in (0, 20, 60, 100):
        th = truth(phi25, 12, 80, dEa); pts = by_T(design(th, (40, 50, 60, 70), 'iso')); blocks = []; ph = []
        for T in (40, 50, 60, 70):
            k1, k2 = rates(th, T); kap = k1 + k2; f = k1 / kap; vL, vk, c = stage1(kap * np.asarray(pts[T]), cv, 0.0)
            D = np.diag([1 / (1 - f), 1.0]); blocks.append(D @ np.array([[vL, c], [c, vk]]) @ D); ph.append(f)
        w = np.array([1 / S[0, 0] for S in blocks]); se_sep = np.sqrt(np.linalg.inv((X.T * w) @ X)[1, 1])
        Z = sum(np.kron(np.eye(2), X[i][None, :]).T @ np.linalg.inv(S) @ np.kron(np.eye(2), X[i][None, :]) for i, S in enumerate(blocks))
        se_gls = np.sqrt(np.linalg.inv(Z)[1, 1]); Ms = [np.linalg.inv(S) for S in blocks]
        ev = np.concatenate([np.linalg.eigvals(np.linalg.solve(Ms[0], M)).real for M in Ms[1:]])
        print(f"  dEa={dEa:3d}: φ_i {min(ph):.3f}–{max(ph):.3f} | (logit φ, ln κ) の固有値比 {ev.min():.2f}–{ev.max():.2f} | SE 別々 / GLS = {se_sep / se_gls:.4f}")
    print("  → 比例(= 別々の WLS が GLS に厳密に一致)は φ_i が全条件で等しいとき、すなわち ΔEa = ΔB = 0 の下でだけ厳密。それ以外の損失は 0.1 % 未満")
