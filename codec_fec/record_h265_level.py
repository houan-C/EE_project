"""Per-frame H.265 bytes for a given TX_H265 level (scale of 640x360, CRF), GOP=1 and GOP=2, x265 info SEI on/off."""
import sys,csv,cv2,numpy as np;sys.path.insert(0,'/home/claude/cc/lib')
from hevc import encode
LEV={4:(1.0,24),3:(0.75,30),2:(0.5,36),1:(0.25,42),0:(0.125,50)}
lv=int(sys.argv[1]); sc,crf=LEV[lv]
for v in ['fly_1','fly_2']:
    w=int(640*sc); h=int(360*sc); w-=w%2; h-=h%2          # same as create_encoder()
    cap=cv2.VideoCapture(f'/mnt/user-data/uploads/EE_project/test_video/prep_640x360/{v}_640x360.mp4'); fr=[]
    while True:
        ok,f=cap.read()
        if not ok: break
        fr.append(f if (w,h)==(640,360) else cv2.resize(f,(w,h),interpolation=cv2.INTER_AREA))
    fr=np.array(fr)
    cols={}
    for gop in (1,2):
        cols[gop]=([len(x) for x,_ in encode(fr,crf,gop,extra='info=0')],[len(x) for x,_ in encode(fr,crf,gop,extra='')])
    with open(f'{v}_frame_bytes_L{lv}.csv','w',newline='') as f:
        wr=csv.writer(f); wr.writerow(['frame','h265_gop1_bytes','h265_gop1_bytes_with_x265_info_sei','h265_gop2_type','h265_gop2_bytes','h265_gop2_bytes_with_x265_info_sei'])
        for i in range(len(fr)): wr.writerow([i,cols[1][0][i],cols[1][1][i],'I' if i%2==0 else 'P',cols[2][0][i],cols[2][1][i]])
    print(v,f'{w}x{h} CRF {crf}','GOP1 mean %.0f B (with SEI %.0f)'%(np.mean(cols[1][0]),np.mean(cols[1][1])))
