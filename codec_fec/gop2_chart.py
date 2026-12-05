"""GOP=2 version of gop1_chart.py: I+P of each GOP form ONE FEC block (k = ceil((I+40 + P+40)/222)), +r parity per GOP.
arg: level (2 or 3). x265 info SEI removed."""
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
    b=d.h265_gop2_bytes.values; n2=len(b)//2*2
    I=b[0:n2:2]; P=b[1:n2:2]
    k=np.array([max(1,math.ceil((i+OVH+p+OVH)/PAY)) for i,p in zip(I,P)])
    reps=math.ceil(200000/len(k)); K=np.tile(k,reps); mk=k.mean()
    rng=np.random.default_rng(1)
    for r in RS:
        n=K+r; bounds=np.concatenate(([0],np.cumsum(n)))
        tx=min(SRC,PPS*2/(mk+r))
        lab='無 FEC' if r==0 else f'每 GOP +{r} 包（開銷 {r/mk:.0%}）'
        for p in PSRS:
            for L in LS:
                if L>1 and not gilbert_valid(1-p,L): continue
                m=gen_loss(int(bounds[-1]),1-p,L,rng)
                lost=np.add.reduceat(m.astype(np.int32),bounds[:-1])
                s=float((lost<=r).mean())
                rows.append(dict(video=v,scheme=lab,r=r,psr=p,L=L,mean_k_per_gop=mk,tx_fps=tx,gop_survival=s,effective_fps=tx*s))
    df=pd.DataFrame([x for x in rows if x['video']==v])
    fig,axes=plt.subplots(2,3,figsize=(16.5,8.6),squeeze=False,sharey=True)
    for ax,L in zip(axes.flat,LS):
        ax.tick_params(labelleft=True)
        for r in RS:
            x=df[(df.r==r)&(df.L==L)].sort_values('psr')
            ax.plot(x.psr*100,x.effective_fps,marker='o',label=x.scheme.iloc[0])
        ax.set_title('隨機遺失 (L=1)' if L<=1 else f'連續遺失 L={L}'); ax.set_xlabel('封包成功率 (%)'); ax.set_ylabel('有效 FPS')
        ax.invert_xaxis(); ax.grid(True,alpha=0.3); ax.legend(fontsize=8)
    ax=axes.flat[5]; ax.axis('off')
    kk=pd.Series(k).value_counts(normalize=True).sort_index()
    items=[f'{i}包 {f:.0%}' for i,f in kk.items() if f>=0.03]
    dist='、'.join(items[:5])+('\n'+'、'.join(items[5:]) if len(items)>5 else '')
    ax.text(0.02,0.9,f'每個 GOP（I+P）包數分布（≥3%）：\n{dist}\nI 平均 {I.mean():.0f} B、P 平均 {P.mean():.0f} B\n（每包 222 B，每幀含 40 B 加密標頭；已移除 x265 版本資訊 SEI）\n\nI 和 P 合成一個 FEC 區塊：掉的包 ≤ r 時兩幀一起救回，\n否則兩幀一起丟（I 不見時 P 也無法正確解碼）\n\n送得出的 FPS 上限 = min(29.97, 2 × 150 ÷ (每 GOP 平均包數 + r))',va='top',fontsize=10.5,transform=ax.transAxes)
    fig.suptitle(f'H.265 有效 FPS（{v}，Level {LV}（{RES}）逐幀大小，平均 {mk:.2f} 包/GOP，GOP=2，空中上限 150 包/秒，各圖縱軸相同）')
    fig.tight_layout(); fig.savefig(f'/home/claude/cc/simple/{v}_gop2_fec{SUF}.png',dpi=130)
    print(v,'L'+LV,'mean k/GOP %.2f'%mk,dist,'I %.0f P %.0f'%(I.mean(),P.mean()))
pd.DataFrame(rows).to_csv(f'/home/claude/cc/simple/gop2_fec_results{SUF}.csv',index=False,encoding='utf-8-sig')
