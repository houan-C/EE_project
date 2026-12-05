"""Per-frame bytes at Level 2 (every source frame, 29.97 fps, no channel limit)."""
import sys,csv,cv2,numpy as np;sys.path.insert(0,'/home/claude/cc/lib')
from hevc import encode
import avifsim as A
for v in ['fly_1','fly_2']:
    fr320=np.load(f'/home/claude/cc/data/{v}.npy')               # 640x360 -> 320x180 INTER_AREA (= TX_H265 level 2)
    rows={}
    for gop in (1,2):
        a=encode(fr320,36,gop,extra='info=0'); b=encode(fr320,36,gop,extra='')
        rows[gop]=([len(x) for x,_ in a],[len(x) for x,_ in b],[t for _,t in a])
    # AVIF level 2: ratio 0.48 of 640x360 -> 307x172, quality 22, cv2.resize default (bilinear) like TX
    cap=cv2.VideoCapture(f'/mnt/user-data/uploads/EE_project/test_video/prep_640x360/{v}_640x360.mp4'); fa=[]
    while True:
        ok,f=cap.read()
        if not ok: break
        fa.append(cv2.resize(f,(307,172)))
    fa=np.array(fa); assert len(fa)==len(fr320)
    A.PPS=1e12   # channel never busy -> every TX state is sent (no overwrite), as if all frames go out
    sent,st=A.run_tx(fa,22,0,0,ratio_wh=(307,172))
    av={s['i']:s for s in sent}
    with open(f'/home/claude/cc/simple/{v}_frame_bytes.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['frame','h265_gop1_bytes','h265_gop1_bytes_with_x265_info_sei','h265_gop2_type','h265_gop2_bytes','h265_gop2_bytes_with_x265_info_sei','avif_type','avif_bytes','avif_crop_w','avif_crop_h'])
        for i in range(len(fr320)):
            s=av.get(i)
            w.writerow([i,rows[1][0][i],rows[1][1][i],'I' if i%2==0 else 'P',rows[2][0][i],rows[2][1][i],
                        ('FULL' if s['full'] else 'BBOX') if s else 'SKIP', s['nbytes'] if s else 0,
                        (s['rect'][2]-s['rect'][0]) if s else 0,(s['rect'][3]-s['rect'][1]) if s else 0])
    print(v,len(fr320),dict(st))
