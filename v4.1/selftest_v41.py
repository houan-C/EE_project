#!/usr/bin/env python3
"""
selftest_v41.py — 不需要 CC1352、不需要 PyAV 的離線自我測試。

1. RS 抹除碼：隨機的 k、r、遺失位置，確認「收到任意 k 包就能還原、少於 k 包就判定失敗」。
2. 端到端：用 ffmpeg（與 TX 相同的 x265 參數）把測試影片編成 H.265 GOP2，
   照 TX 程式的方式組區塊、加密、FEC、每秒 113 包排程（只送最新區塊、沒資料送填充包），
   套用 11/29 實測的掉包序列，再包成 RX 韌體的輸出格式，交給 RX 程式的解析流程，
   最後把還原出來的 H.265 交給 ffmpeg 解碼，確認：
     - 對齊時：成功的區塊數 = 「區塊內遺失封包數 <= r」的區塊數（與報告的模擬模型完全相同）
     - 錯位時（韌體把 RF 封包邊界錯開）：仍能正確解析，只是成功的區塊較少
     - 解出來的幀數 = 成功區塊數 × 2，沒有任何解碼錯誤
用法：python selftest_v41.py [--video ../test_video/prep_640x360/fly_1_640x360.mp4] [--trace ...]
需要：ffmpeg（含 libx265）、numpy、opencv-python、cryptography
"""
import argparse
import os
import random
import subprocess
import sys
import tempfile

import cv2
import numpy as np

import h265fec_common as C

HERE = os.path.dirname(os.path.abspath(__file__))


def test_rs():
    random.seed(1)
    for _ in range(500):
        k = random.randint(1, 30)
        r = random.randint(0, 4)
        dp = [os.urandom(C.PAY_LEN) for _ in range(k)]
        allp = dp + C.rs_encode(dp, r)
        keep = random.sample(range(k + r), k + r - random.randint(0, r))
        assert C.rs_decode({i: allp[i] for i in keep}, k, r) == dp
        if k > 1:
            few = random.sample(range(k + r), k - 1)
            assert C.rs_decode({i: allp[i] for i in few}, k, r) is None
    print('[1] RS 抹除碼：500 組隨機測試通過')


def encode_aus(video, crf, seconds):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
    sw, sh = int(cap.get(3)), int(cap.get(4))
    W, H = C.ENC_W, int(round(C.ENC_W * sh / sw / 2)) * 2
    frames = []
    while len(frames) < int(seconds * fps):
        ok, f = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        frames.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
    raw = np.stack(frames).tobytes()
    hevc = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}',
                           '-r', f'{fps}', '-i', '-', '-pix_fmt', 'yuv420p', '-c:v', 'libx265', '-preset', 'ultrafast',
                           '-tune', 'zerolatency', '-crf', str(crf), '-x265-params', C.X265_PARAMS, '-f', 'hevc', '-'],
                          input=raw, capture_output=True, check=True).stdout
    # 切成 access unit：參數集（VPS/SPS/PPS）或「畫面的第一個 slice」開始新的一幀（與 PyAV 每次輸出一個 packet 相同）
    aus, cur = [], []
    for t, nb in C.split_nals(hevc):
        sc = 4 if nb[:4] == b'\x00\x00\x00\x01' else 3
        first_slice = t <= 21 and (nb[sc + 2] & 0x80)
        starts_au = (t in (32, 35)) or (first_slice and not (cur and cur[-1][0] in (32, 33, 34)))
        if starts_au and any(tt <= 21 for tt, _ in cur):
            aus.append(b''.join(x for _, x in cur))
            cur = []
        cur.append((t, nb))
    aus.append(b''.join(x for _, x in cur))
    types = ['I' if any(t in (19, 20, 21) for t, _ in C.split_nals(au)) else 'P' for au in aus]
    return aus, types, fps, (W, H)


def emulate(aus, types, fps, mode, trace, offset):
    crypto = C.Crypto()
    r = C.MODES[mode]['r']
    n_slots = len(trace)
    # TX：每幀的產生時間；I+P 完成時產生一個區塊
    blocks, pend_I, blk = [], None, 0
    for i, (img, ty) in enumerate(zip(aus, types)):
        if ty == 'I':
            pend_I = (i, img)
        elif pend_I is not None:
            recs = [crypto.seal(C.T_I, mode, pend_I[0], pend_I[1]), crypto.seal(C.T_P, mode, i, img)]
            pkts, k = C.block_to_packets(blk, recs, r)
            blocks.append(dict(t=i / fps, blk=blk, pkts=pkts, k=k, frames=(pend_I[0], i)))
            blk += 1
            pend_I = None
    # 傳送器：每個時槽送一包；只送最新區塊
    stream, owner, bi, pending, current, filler = [], [], 0, None, [], 0
    sent = []
    for s in range(n_slots):
        t = s / C.PPS
        while bi < len(blocks) and blocks[bi]['t'] <= t:
            pending = blocks[bi]
            bi += 1
        if not current and pending is not None:
            current = list(pending['pkts'])
            sent.append(dict(b=pending, start=s))
            pending = None
        if current:
            stream.append(current.pop(0))
            owner.append(len(sent) - 1)
        else:
            stream.append(C.build_filler(filler))
            filler += 1
            owner.append(-1)
    expect = 0
    for j, sb in enumerate(sent):
        n = len(sb['b']['pkts'])
        if sb['start'] + n <= n_slots and trace[sb['start']:sb['start'] + n].sum() <= r:
            expect += 1
    # RF：位元組流依 offset 切成 230 B 的 RF 封包；trace[j]=1 代表第 j 個 RF 封包遺失
    bs = b''.join(stream)
    fw = bytearray(b'\x07\x01\x02')       # 開頭放一點垃圾，測試同步
    for j in range(n_slots - 1):
        if trace[j]:
            continue
        p = bs[j * C.PKT_LEN + offset:(j + 1) * C.PKT_LEN + offset]
        fw += bytes([len(p)]) + p + bytes([(-70) & 0xFF, 0x80])
    # RX：與 RX_H265_FEC.py 相同的流程（解碼改用 ffmpeg）
    fp, re_, ba = C.FirmwareParser(), C.PacketReassembler(), C.BlockAssembler(crypto)
    out, n_frames_rec = [], 0
    for a in range(0, len(fw), 777):               # 模擬序列埠一次讀到一段
        for payload, rssi in fp.feed(fw[a:a + 777]):
            for q in re_.feed(payload):
                recs = ba.feed(*q)
                if not recs:
                    continue
                for typ, m, seq, data in recs:
                    out.append(data)
                    n_frames_rec += 1
    return dict(blocks_made=len(blocks), blocks_sent=len(sent), expect_ok=expect, st=ba.st, frames=n_frames_rec,
                stream=b''.join(out), bad_crc=re_.bad_crc, resyncs=fp.resyncs)


def count_decoded(hevc):
    with tempfile.NamedTemporaryFile(suffix='.hevc', delete=False) as f:
        f.write(hevc)
        p = f.name
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True)
    os.remove(p)
    return r.stdout.__len__(), r.stderr.decode(errors='ignore').strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default=os.path.join(HERE, '..', 'test_video', 'prep_640x360', 'fly_1_640x360.mp4'))
    ap.add_argument('--trace', default=os.path.join(HERE, '..', 'results', 'test_20261129_090802', 'trace_r1_s0_113pps.txt'))
    ap.add_argument('--seconds', type=float, default=60)
    a = ap.parse_args()
    test_rs()
    tr = np.frombuffer(open(a.trace).read().strip().encode(), np.uint8) - ord('0')
    print(f'掉包序列：{a.trace}（{len(tr)} 包，成功率 {100 * (1 - tr.mean()):.2f}%）')
    ok_all = True
    for mode in (1, 0):
        m = C.MODES[mode]
        aus, types, fps, (W, H) = encode_aus(a.video, m['crf'], a.seconds)
        n_slots = int(a.seconds * C.PPS)
        for name, trace, off in [('不掉包', np.zeros(n_slots, np.uint8), 0), ('3.9 km 實測（對齊）', tr[:n_slots], 0),
                                 ('3.9 km 實測（錯位 37 B）', tr[:n_slots], 37)]:
            res = emulate(aus, types, fps, mode, trace, off)
            nbytes, err = count_decoded(res['stream']) if res['stream'] else (0, '')
            dec_frames = nbytes // (W * H)
            # 對齊時應與模型一致（最後一個區塊可能只收到 k 包就完成，所以容許多 1）
            ok = (0 <= res['st']['blocks_ok'] - res['expect_ok'] <= 1 if off == 0 else res['st']['blocks_ok'] <= res['expect_ok'])
            ok = ok and res['blocks_made'] > 0 and dec_frames == res['frames'] and not err and res['st']['auth_fail'] == 0
            ok_all &= ok
            print(f"[2] {m['name']}（CRF {m['crf']}, r={m['r']}）{name}：產生 {res['blocks_made']} 區塊、送出 {res['blocks_sent']}、"
                  f"成功 {res['st']['blocks_ok']}（其中靠 FEC {res['st']['blocks_fec']}）、模型預期 {res['expect_ok']}；"
                  f"解出 {dec_frames} 幀（應為 {res['frames']}）；驗證失敗 {res['st']['auth_fail']}；"
                  f"CRC 不符 {res['bad_crc']}；{'通過' if ok else '失敗'}" + (f'｜ffmpeg：{err[:200]}' if err else ''),
                  flush=True)
    print('全部通過' if ok_all else '有測試失敗')
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
