#!/usr/bin/env python3
"""
build_engines.py  —  在自己的電腦上產生 FINALE 接收端要用的兩個 TensorRT engine

    python build_engines.py            產生（已存在就跳過）並檢查
    python build_engines.py --force    重新產生

.engine 綁定顯卡型號和 TensorRT 版本，不能從別人的電腦複製，也不在 git 裡，所以每台電腦要自己跑一次。
請用跑 RX 的同一個 Python 執行。來源和輸出都在 EE_project\\models：
    realesr-general-x4v3_480x270_fp16.onnx → .engine
    flownet_flow_fp16.onnx                 → flownet_512x320_flow_fp16.engine
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = next((r for r in (os.environ.get("FINALE_ROOT"), os.path.dirname(HERE), r"D:\EE_project")
             if r and os.path.isdir(os.path.join(r, "FINALE", "core"))), None)
if ROOT is None:
    sys.exit("[錯誤] 找不到 FINALE/core，本資料夾要放在 EE_project 底下")
MODELS = os.path.join(ROOT, "models")

JOBS = (
    ("realesr-general-x4v3_480x270_fp16.onnx", "realesr-general-x4v3_480x270_fp16.engine", {}),
    ("flownet_flow_fp16.onnx", "flownet_512x320_flow_fp16.engine",
     {"imgs": (1, 6, 320, 512), "timestep": (1,)}),
)


def build(trt, src, dst, shapes):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    explicit = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
    old = int(trt.__version__.split(".")[0]) < 10
    network = builder.create_network(1 << int(explicit) if old and explicit is not None else 0)
    parser = trt.OnnxParser(network, logger)
    with open(src, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print("  ", parser.get_error(i))
            raise RuntimeError(f"無法解析 {src}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    if hasattr(trt.BuilderFlag, "FP16"):
        config.set_flag(trt.BuilderFlag.FP16)
    if shapes:
        profile = builder.create_optimization_profile()
        for name, s in shapes.items():
            profile.set_shape(name, s, s, s)
        config.add_optimization_profile(profile)

    t0 = time.time()
    data = builder.build_serialized_network(network, config)
    if data is None:
        raise RuntimeError(f"{os.path.basename(dst)} 建置失敗")
    with open(dst, "wb") as f:
        f.write(data)
    print(f"[完成] {dst}  ({time.time() - t0:.0f} 秒, {os.path.getsize(dst) / 1e6:.1f} MB)")


def check():
    """用 FINALE 實際的推論程式跑一對平移的測試圖，確認結果合理、速度夠快。"""
    import cv2
    import numpy as np
    sys.path.insert(0, ROOT)
    from FINALE.core.stvsr_engine import HybridStvsrEngine

    eng = HybridStvsrEngine()
    print(f"[檢查] {eng.status_msg}")
    if not (eng.sr_available and eng.rife_available):
        sys.exit("[失敗] engine 沒有全部載入成功，請看上面的訊息")

    rng = np.random.default_rng(0)
    # 對比不能太強：兩張平均差超過 55 會被 FINALE 當成場景切換而不補幀（這組約 27）
    big = cv2.resize(rng.integers(70, 186, (20, 36, 3), np.uint8), (560, 300), interpolation=cv2.INTER_CUBIC)
    a, b = big[10:280, 20:500], big[10:280, 32:512]          # 內容往左平移 12 px
    truth = cv2.resize(big[10:280, 26:506], (1920, 1080), interpolation=cv2.INTER_CUBIC)

    _, st = eng.process_keyframe(None, a, True, True)
    out, _ = eng.process_keyframe(st, b, True, True)
    if len(out) != 6:
        sys.exit(f"[失敗] 應該輸出 6 張，實際 {len(out)} 張")
    crop = np.s_[80:-80, 160:-160]
    key = cv2.PSNR(cv2.resize(b, (1920, 1080), interpolation=cv2.INTER_CUBIC)[crop], out[5][0][crop])
    mid = cv2.PSNR(truth[crop], out[2][0][crop])
    still = cv2.PSNR(truth[crop], cv2.resize(a, (1920, 1080), interpolation=cv2.INTER_CUBIC)[crop])
    print(f"[檢查] Real-ESRGAN 對照雙三次放大 {key:.1f} dB；RIFE 中間幀 {mid:.1f} dB（不補幀時 {still:.1f} dB）")

    n = 20
    t0 = time.perf_counter()
    for i in range(n):
        _, st = eng.process_keyframe(st, a if i % 2 else b, True, True)
    ms = (time.perf_counter() - t0) / n * 1000
    print(f"[檢查] 每個關鍵幀 {ms:.0f} ms（平衡模式要 < 200 ms，高流暢模式要 < 102 ms）")
    if key < 22 or mid < still + 3:
        sys.exit("[失敗] 畫面結果不正常，先不要用，請把上面的訊息留下來查")
    print("[OK] 兩個 engine 都可以用了")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="已存在也重新產生")
    args = ap.parse_args()
    try:
        import tensorrt as trt
    except ImportError:
        sys.exit("[錯誤] 這個 Python 沒有 tensorrt，請改用跑 RX 的那個 Python")
    print(f"TensorRT {trt.__version__}；模型資料夾 {MODELS}")
    for src, dst, shapes in JOBS:
        dst = os.path.join(MODELS, dst)
        if os.path.exists(dst) and not args.force:
            print(f"[跳過] 已存在 {dst}")
            continue
        print(f"[建置] {src}（可能要幾分鐘）…")
        build(trt, os.path.join(MODELS, src), dst, shapes)
    check()


if __name__ == "__main__":
    main()
