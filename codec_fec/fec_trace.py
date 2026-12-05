"""Frame-level FEC simulation driven by per-frame byte traces (same model as fec_sim.py video mode).
unit = one FEC block. GOP1: 1 frame/block. GOP2: I+P in one block (2 frames). AVIF: each sent FULL/BBOX frame own block."""
import sys,math,json,csv,numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/cc/lib')
from chan import gen_loss, gilbert_valid
PAY=222; PPS=150.0; SRC=30000/1001
OVH_H=40; OVH_A=52
PSRS=[0.999,0.99,0.95,0.9,0.8,0.7,0.6,0.5,0.4,0.3]; LS=[1,2,4,8,16]; RS=[0,1,2,3,4,6,9,13,20]
def k_of(b): return max(1,math.ceil(b/PAY))
def units(d, scheme):
    """returns k per block, frames per block, block is FULL?, and number of source frames needing a send per source frame"""
    if scheme.startswith('gop1'):
        col='h265_gop1_bytes'+('_with_x265_info_sei' if 'sei' in scheme else '')
        return np.array([k_of(b+OVH_H) for b in d[col]]), np.ones(len(d)), None, 1.0
    if scheme.startswith('gop2'):
        col='h265_gop2_bytes'+('_with_x265_info_sei' if 'sei' in scheme else '')
        b=d[col].values; n=len(b)//2*2
        ks=np.array([k_of(b[i]+OVH_H+b[i+1]+OVH_H) for i in range(0,n,2)])
        return ks, np.full(len(ks),2.0), None, 1.0
    x=d[d.avif_type!='SKIP']
    return np.array([k_of(b+OVH_A) for b in x.avif_bytes]), np.ones(len(x)), (x.avif_type=='FULL').values, len(x)/len(d)
def run(v, scheme, nblocks=200000, seed=1):
    d=pd.read_csv(f'/home/claude/cc/simple/{v}_frame_bytes.csv')
    ks,fpb,isfull,send_frac=units(d,scheme)
    rng=np.random.default_rng(seed); rows=[]
    reps=int(math.ceil(nblocks/len(ks)))
    K=np.tile(ks,reps); F=np.tile(fpb,reps); FU=np.tile(isfull,reps) if isfull is not None else None
    for r in RS:
        n=K+r; bounds=np.concatenate(([0],np.cumsum(n)))
        frames_per_pkt=F.sum()/n.sum()                      # source frames carried per packet
        tx_fps=min(SRC*send_frac, PPS*frames_per_pkt)       # send-rate cap (frames/s actually transmitted)
        for psr in PSRS:
            for L in LS:
                if L>1 and not gilbert_valid(1-psr,L): continue
                mask=gen_loss(int(bounds[-1]),1-psr,L,rng)
                lost=np.add.reduceat(mask.astype(np.int32),bounds[:-1])
                ok=lost<=r
                surv=float((ok*F).sum()/F.sum())
                row=dict(video=v,scheme=scheme,r=r,psr=psr,L=L,mean_k=float((K*F).sum()/F.sum()) if scheme.startswith('gop2') else float(K.mean()),
                         mean_pkts_per_frame=float(1/frames_per_pkt),tx_fps=tx_fps,frame_survival=surv,effective_fps=tx_fps*surv)
                if FU is not None: row['full_survival']=float(ok[FU].mean()) if FU.any() else None
                rows.append(row)
    return rows
if __name__=='__main__':
    allr=[]
    for v in ['fly_1','fly_2']:
        for s in ['gop1','gop2','avif','gop1_sei','gop2_sei']:
            rr=run(v,s); allr+=rr; print(v,s,'k=%.2f'%rr[0]['mean_k'],'noFEC tx_fps %.2f'%rr[0]['tx_fps'],flush=True)
    pd.DataFrame(allr).to_csv('/home/claude/cc/simple/fec_trace_results.csv',index=False)
