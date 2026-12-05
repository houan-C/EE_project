"""Same chart as fec_sim.py video mode (GOP=1), per-frame byte trace of a TX_H265 level (arg: level, default 2); x265 info SEI removed."""
import sys,math,numpy as np,pandas as pd,matplotlib
LV=sys.argv[1] if len(sys.argv)>1 else '2'
SUF='' if LV=='2' else f'_L{LV}'
RES={'2':'320×180, CRF 36','3':'480×270, CRF 30'}[LV]
sys.path.insert(0,'/home/claude/cc/lib')
from chan import gen_loss, gilbert_valid
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Noto Sans CJK TC','Noto Sans CJK JP','DejaVu Sans']; plt.rcParams['axes.unicode_minus']=False
PAY=222; PPS=150.0; SRC=30000/1001; OVH=40
PSRS=[0.999,0.998,0.995,0.99,0.98,0.97,0.95,0.9,0.8,0.7,0.6,0.5,0.4,0.3]; LS=[1,2,4,8,16]; RS=[0,1,2,3,4,6,9,13,20]
rows=[]
for v in ['fly_1','fly_2']:
    d=pd.read_csv(f'/home/claude/cc/simple/{v}_frame_bytes{SUF}.csv')
    k=np.array([max(1,math.ceil((b+OVH)/PAY)) for b in d.h265_gop1_bytes])
    reps=math.ceil(200000/len(k)); K=np.tile(k,reps); mk=k.mean()
    rng=np.random.default_rng(1)
    for r in RS:
        n=K+r; bounds=np.concatenate(([0],np.cumsum(n)))
        tx=min(SRC,PPS/(mk+r))
        lab='無 FEC' if r==0 else f'每幀 +{r} 包（開銷 {r/mk:.0%}）'
        for p in PSRS:
            for L in LS:
                if L>1 and not gilbert_valid(1-p,L): continue
                m=gen_loss(int(bounds[-1]),1-p,L,rng)
                lost=np.add.reduceat(m.astype(np.int32),bounds[:-1])
                s=float((lost<=r).mean())
                rows.append(dict(video=v,scheme=lab,r=r,psr=p,L=L,mean_k=mk,tx_fps=tx,frame_survival=s,effective_fps=tx*s))
    df=pd.DataFrame([x for x in rows if x['video']==v])
    fig,axes=plt.subplots(2,3,figsize=(16.5,8.6),squeeze=False,sharey=True)
    axes.flat[5].axis('off')
    for ax,L in zip(axes.flat,LS):
        ax.tick_params(labelleft=True)
        for r in RS:
            x=df[(df.r==r)&(df.L==L)].sort_values('psr')
            ax.plot(x.psr*100,x.effective_fps,marker='o',label=x.scheme.iloc[0])
        ax.set_title('隨機遺失 (L=1)' if L<=1 else f'連續遺失 L={L}'); ax.set_xlabel('封包成功率 (%)'); ax.set_ylabel('有效 FPS')
        ax.invert_xaxis(); ax.grid(True,alpha=0.3); ax.legend(fontsize=8)
    kk=pd.Series(k).value_counts(normalize=True).sort_index()
    dist='、'.join(f'{i} 包 {f:.0%}' for i,f in kk.items() if f>=0.005)
    fig.suptitle(f'H.265 有效 FPS（{v}，Level {LV}（{RES}）逐幀大小，平均 {d.h265_gop1_bytes.mean():.0f} B，平均 {mk:.2f} 包/幀，GOP=1，空中上限 150 包/秒，各圖縱軸相同）')
    axes.flat[5].text(0.02,0.9,f'每幀包數分布：{dist}\n（每包 222 B，含 40 B 加密標頭；\n 已移除 x265 版本資訊 SEI）\n\n送得出的 FPS 上限 = min(29.97, 150 ÷ (平均包數 + r))',va='top',fontsize=11,transform=axes.flat[5].transAxes)
    fig.tight_layout(); fig.savefig(f'/home/claude/cc/simple/{v}_gop1_fec{SUF}.png',dpi=130)
    print(v,'mean k %.2f'%mk,dist)
pd.DataFrame(rows).to_csv(f'/home/claude/cc/simple/gop1_fec_results{SUF}.csv',index=False,encoding='utf-8-sig')
