import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Noto Sans CJK TC','Noto Sans CJK JP','DejaVu Sans']; plt.rcParams['axes.unicode_minus']=False
d=pd.read_csv('/home/claude/cc/simple/fec_trace_results.csv')
best=d.loc[d.groupby(['video','scheme','psr','L']).effective_fps.idxmax()].reset_index(drop=True)
best.to_csv('/home/claude/cc/simple/best_r.csv',index=False)
sty={'gop1':('H.265 GOP=1','#1C5CAB','-','o'),'gop2':('H.265 GOP=2','#2E8B57','-','s'),'avif':('AVIF 動態差分','#B5481A','-','^'),
     'gop1_sei':('H.265 GOP=1（含 2.3 KB SEI）','#1C5CAB',':','o'),'gop2_sei':('H.265 GOP=2（含 SEI）','#2E8B57',':','s')}
for v in ['fly_1','fly_2']:
    fig,axes=plt.subplots(2,3,figsize=(17,9.5)); axes=axes.flat
    for ax,L in zip(axes,[1,2,4,8,16]):
        for s,(lab,c,ls,mk) in sty.items():
            x=best[(best.video==v)&(best.scheme==s)&(best.L==L)].sort_values('psr')
            ax.plot(x.psr*100,x.effective_fps,ls=ls,color=c,marker=mk,ms=4,label=lab,alpha=0.55 if ls==':' else 1)
        ax.set_title(f'L = {L}'+('（隨機遺失）' if L==1 else ''),fontsize=13); ax.set_xlabel('封包成功率 (%)'); ax.set_ylabel('有效 FPS（最佳 r）')
        ax.set_xlim(102,28); ax.set_ylim(0,31); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=9,loc='upper right')
    ax=axes[5]; ax.axis('off')
    ax.text(0,0.95,f'{v}，Level 2，150 包/秒，每包 222 B\n每個點都取該成功率下有效 FPS 最高的 r\nr 候選：0,1,2,3,4,6,9,13,20\nGOP=2：I+P 一起當一個 FEC 區塊\nAVIF：每個 FULL/BBOX 幀各自一個區塊，\n           沒動作而跳過的幀不送、不算進 FPS',va='top',fontsize=11)
    fig.suptitle(f'{v}：三種編碼的有效 FPS vs 封包成功率',fontsize=15); fig.tight_layout()
    fig.savefig(f'/home/claude/cc/simple/{v}_eff_fps.png',dpi=110)
print(best[(best.L.isin([1,4,16]))&(best.psr.isin([0.99,0.9,0.7,0.5,0.3]))].pivot_table(index=['video','L','psr'],columns='scheme',values=['effective_fps','r']).round(2).to_string())
