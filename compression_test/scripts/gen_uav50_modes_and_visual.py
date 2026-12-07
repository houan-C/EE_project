"""Encode UAVdataset50 High-Smoothness mode (GOP=2 CRF=36) and generate visual comparison figure for Sec 4.2."""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import json
import multiprocessing as mp
import subprocess
import tempfile
import cv2
import numpy as np

from compression_test.scripts.bench_uav50 import W, H, run_ffmpeg_codec


def enc_smooth(vp: str) -> dict:
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(vp)
    fb, fg = [], []
    while True:
        ret, f = cap.read()
        if not ret:
            break
        r = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
        fb.append(r)
        fg.append(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY))
    cap.release()
    with tempfile.TemporaryDirectory() as td:
        y4m = os.path.join(td, "in.y4m")
        p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-pix_fmt", "yuv420p", y4m],
            stdin=subprocess.PIPE,
        )
        for f in fb:
            p.stdin.write(f.tobytes())
        p.stdin.close()
        p.wait()
        sz_s, sm_s = run_ffmpeg_codec(y4m, fg, "libx265", "36", 2, td, "g2_c36")
    return {"video": os.path.basename(vp), "sizes": sz_s, "ssim": sm_s}


def make_visual_fig():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fp in [
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSerifCJK-Regular.ttc",
    ]:
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # Pick representative frame from UAVdataset50/01.mp4 and 20.mp4
    samples = [("UAVdataset50/01.mp4", 60, (90, 180, 120, 260)), ("UAVdataset50/20.mp4", 60, (70, 160, 160, 300))]
    fig, axes = plt.subplots(3, 3, figsize=(11.5, 7.6), dpi=180)
    col_titles = ["未壓縮參考 (480×270)", "高畫質模式 (GOP=2, CRF=31.3)", "高流暢模式 (GOP=2, CRF=36)"]
    for r_idx, (vp, fno, crop_box) in enumerate(samples):
        cap = cv2.VideoCapture(vp)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fno)
        ok, frame = cap.read()
        cap.release()
        ref = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        with tempfile.TemporaryDirectory() as td:
            # write small 10-frame clip around fno so GOP=2 P-frame is faithful
            cap = cv2.VideoCapture(vp)
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fno - 5))
            clip = []
            for _ in range(10):
                ok, f = cap.read()
                if not ok:
                    break
                clip.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
            cap.release()
            y4m = os.path.join(td, "c.y4m")
            pin = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-pix_fmt", "yuv420p", y4m],
                stdin=subprocess.PIPE,
            )
            for f in clip:
                pin.stdin.write(f.tobytes())
            pin.stdin.close()
            pin.wait()
            dec_imgs = [cv2.cvtColor(clip[5], cv2.COLOR_BGR2RGB)]
            for crf in ("31.3", "36"):
                mp4 = os.path.join(td, f"{crf}.mp4")
                yuv = os.path.join(td, f"{crf}.yuv")
                subprocess.run([
                    "ffmpeg", "-y", "-loglevel", "error", "-i", y4m, "-c:v", "libx265",
                    "-preset", "ultrafast", "-tune", "zerolatency", "-crf", crf, "-g", "2",
                    "-x265-params", "keyint=2:min-keyint=2:scenecut=0:bframes=0:info=0:repeat-headers=0:threads=1",
                    mp4,
                ], check=True)
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4, "-f", "rawvideo", "-pix_fmt", "bgr24", yuv], check=True)
                raw = open(yuv, "rb").read()
                fb = W * H * 3
                f5 = np.frombuffer(raw[5 * fb : 6 * fb], dtype=np.uint8).reshape((H, W, 3))
                dec_imgs.append(cv2.cvtColor(f5, cv2.COLOR_BGR2RGB))

        for c_idx in range(3):
            axes[r_idx, c_idx].imshow(dec_imgs[c_idx])
            axes[r_idx, c_idx].axis("off")
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(col_titles[c_idx], fontsize=10.5, fontweight="bold")
            if r_idx == 1:
                y0, y1, x0, x1 = crop_box
                axes[2, c_idx].imshow(dec_imgs[c_idx][y0:y1, x0:x1])
                axes[2, c_idx].axis("off")

    axes[0, 0].set_ylabel("UAVdataset50 #01", fontsize=9.5)
    axes[1, 0].set_ylabel("UAVdataset50 #20", fontsize=9.5)
    axes[2, 0].set_ylabel("#20 局部放大", fontsize=9.5)
    plt.tight_layout()
    for d in ("compression_test/figures", "report/images"):
        plt.savefig(os.path.join(d, "uav50_modes_visual.png"), bbox_inches="tight")
    plt.close(fig)
    print("Saved uav50_modes_visual.png")


def main():
    vids = sorted(glob.glob("UAVdataset50/*.mp4"))
    rows = []
    with ProcessPoolExecutor(max_workers=16, mp_context=mp.get_context("spawn")) as ex:
        for res in ex.map(enc_smooth, vids):
            rows.append(res)
    all_sz = [b for r in rows for b in r["sizes"]]
    i_sz = [b for r in rows for i, b in enumerate(r["sizes"]) if i % 2 == 0]
    p_sz = [b for r in rows for i, b in enumerate(r["sizes"]) if i % 2 == 1]
    sm = float(np.mean([r["ssim"] for r in rows]))
    print(f"GOP=2 CRF=36 (50 vids): avg={np.mean(all_sz):.1f} B | I={np.mean(i_sz):.1f} B | P={np.mean(p_sz):.1f} B | Y-SSIM={sm:.4f}")
    with open("compression_test/results/uav50_gop2_crf36_smooth.json", "w") as f:
        json.dump({"avg_bytes": float(np.mean(all_sz)), "i_bytes": float(np.mean(i_sz)), "p_bytes": float(np.mean(p_sz)), "ssim": sm, "videos": rows}, f)
    make_visual_fig()


if __name__ == "__main__":
    main()
