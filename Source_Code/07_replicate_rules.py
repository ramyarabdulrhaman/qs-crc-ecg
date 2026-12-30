"""Independent replication of all nine rules x 16 pairs at alpha=5% from raw scores. Own threshold code, own random numbers. Usage: 07_replicate_rules.py edge|edgeclean SEED REPEATS"""
import sys, json, numpy as np
from common import RESULTS
from scipy.stats import beta, binom
tag,seed,R=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); z=np.load(RESULTS/f"scores_{tag}_s{seed}.npz"); D={k:z[k] for k in z.files if not k.startswith("ch")}
g=np.random.default_rng([4242,seed,len(tag)]); A=.05; K=4
P=dict(resting=[.7,.2,.1,0,0,0],mixed=[.3,.2,.2,.2,.1,0],ambulatory=[.05,.1,.2,.35,.3,0],harsh=[0,.05,.1,.25,.3,.3]); M=list(P)
y=D["pool_y"]==1; pat=D["pool_patient"]; up,inv=np.unique(pat,return_inverse=True); n=len(y); I=np.arange(n)
pick=lambda a,m,g: (lambda l:a+0)(0)
nv=len(D["val_y"]); edges=np.quantile(D["val_q"][np.arange(nv),g.choice(6,nv,p=P["mixed"])],[.25,.5,.75])
st=lambda q:(q[:,None]>edges).sum(1)
def crc(p,a=A):                       # brute force over all observed scores
    if len(p)==0: return -np.inf
    p=np.sort(p); m=np.searchsorted(p,p,"left"); ok=(m+1)/(len(p)+1)<=a+1e-12; return p[ok].max() if ok.any() else -np.inf
def hp(p,d,a=A):                      # exact binomial test inversion instead of the beta quantile: P(Bin(n,a)<=m)<=d
    if len(p)==0: return -np.inf
    p=np.sort(p); m=np.searchsorted(p,p,"left"); ok=binom.cdf(m,len(p),a)<=d; return p[ok].max() if ok.any() else -np.inf
def wcrc(p,w,wm,a=A):
    o=np.argsort(p); p,w=p[o],w[o]; cum=np.r_[0,np.cumsum(w)][:-1]; ok=(cum+wm)/(w.sum()+wm)<=a; return p[ok].max() if ok.any() else -np.inf
vs=D["val_s"][:,0][D["val_y"]==1]; emp=np.sort(vs)[int(np.floor(A*(len(vs)-1)))]
N=["Fixed 0.5","Empirical sensitivity","Confidence band","Quality gate + CRC","Marginal CRC","Marginal HP","Weighted CRC","QS-CRC","QS-CRC-HP"]
Z={(r,a,b):[] for r in N for a in M for b in M}; empty=0; minn=[]
for it in range(R):
    c=(g.random(len(up))<.5)[inv]; C,T=I[c],I[~c]; L={}
    for m in M:
        lc,lt=g.choice(6,len(C),p=P[m]),g.choice(6,len(T),p=P[m]); L[m]=(D["cal_s"][C,lc],st(D["cal_q"][C,lc]),D["test_s"][T,lt],st(D["test_q"][T,lt]))
    for a in M:
        s,k,_,_=L[a]; yc=y[C]; p,kp=s[yc],k[yc]; minn.append([int((kp==j).sum()) for j in range(K)])
        th={"Fixed 0.5":[.5]*4,"Empirical sensitivity":[emp]*4,"Confidence band":[A]*4,"Quality gate + CRC":[-np.inf]+[crc(p[kp>0])]*3,"Marginal CRC":[crc(p)]*4,"Marginal HP":[hp(p,.1)]*4,"QS-CRC":[crc(p[kp==j]) for j in range(K)],"QS-CRC-HP":[hp(p[kp==j],.1/K) for j in range(K)]}
        sc=np.bincount(k,minlength=K)/len(k)
        for b in M:
            _,_,s2,k2=L[b]; r=np.bincount(k2,minlength=K)/len(k2)/np.maximum(sc,1e-9); th["Weighted CRC"]=[wcrc(p,r[kp],r.max())]*4; yt=y[T]
            cnt=np.bincount(k2[yt],minlength=K); empty+=(cnt==0).sum()
            for q in N:
                e=s2>=np.array(th[q])[k2]; miss=yt&~e; f=np.bincount(k2[miss],minlength=K)/np.where(cnt,cnt,np.nan)
                Z[q,a,b].append([miss.sum()/yt.sum(),e.mean(),*f])
json.dump(dict(tag=tag,seed=seed,R=R,empty=int(empty),cal_pos_by_stratum={M[i]:np.mean(minn[i::4],0).tolist() for i in range(4)},min_pos={M[i]:np.min(minn[i::4],0).tolist() for i in range(4)},
 res={"|".join(k):dict(fnr=float(np.mean([x[0] for x in v])),sd=float(np.std([x[0] for x in v])),viol=float(np.mean([x[0]>A for x in v])),esc=float(np.mean([x[1] for x in v])),k=np.nanmean(np.array(v)[:,2:],0).tolist(),anyk=float(np.mean([np.nanmax(x[2:])>A for x in v]))) for k,v in Z.items()}),open(RESULTS/f"replication_{tag}_s{seed}.json","w"))
print(tag,seed,"empty strata",empty)
