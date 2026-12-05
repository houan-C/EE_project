"""Best r per (level, gop, video, psr, L) with an extended r grid (up to 60) so the optimum is not clipped at r=20."""
import sys,math,numpy as np,pandas as pd
sys.path.insert(0,'/home/claude/cc/lib')
from chan import gen_loss, gilbert_valid
PAY=222; PPS=150.0; SRC=30000/1001; OVH=40
PSRS=[0.999,0.998,0.995,0.99,0.98,0.97,0.95,0.9,0.8,0.7,0.6,0.5,0.4,0.3]; LS=[1,2,4,8,16]
RS=list(range(0,21))+[22,24,27,30,35,40,45,50,60]
gop=int(sys.argv[1]); lv=sys.argv[2]; SUF='' if lv=='2' else f'_L{lv}'
rows=[]
for v in ['fly_1','fly_2']:
    d=pd.read_csv(f'{v}_frame_bytes{SUF}.csv')
    if gop==1:
        k=np.array([max(1,math.ceil((b+OVH)/PAY)) for b in d.h265_gop1_bytes]); fpb=1
    else:
        b=d.h265_gop2_bytes.values; n2=len(b)//2*2
        k=np.array([max(1,math.ceil((b[i]+OVH+b[i+1]+OVH)/PAY)) for i in range(0,n2,2)]); fpb=2
    K=np.tile(k,math.ceil(100000/len(k))); mk=k.mean(); rng=np.random.default_rng(7)
    for p in PSRS:
        for L in LS:
            if L>1 and not gilbert_valid(1-p,L): continue
            best=None
            for r in RS:
                n=K+r; bounds=np.concatenate(([0],np.cumsum(n)))
                m=gen_loss(int(bounds[-1]),1-p,L,rng)
                s=float((np.add.reduceat(m.astype(np.int32),bounds[:-1])<=r).mean())
                tx=min(SRC,PPS*fpb/(mk+r)); e=tx*s
                if best is None or e>best['effective_fps']: best=dict(level=int(lv),gop=gop,video=v,psr=p,L=L,r=r,mean_k_per_block=mk,tx_fps=tx,block_survival=s,effective_fps=e)
            rows.append(best)
pd.DataFrame(rows).to_csv(f'best_r_ext_gop{gop}{SUF}.csv',index=False)
print('done',gop,lv)
