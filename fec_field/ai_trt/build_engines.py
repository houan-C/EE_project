#!/usr/bin/env python3
"""
build_engines.py — 把 models\\ 的 ONNX 轉成 TensorRT engine（在有 NVIDIA 顯卡的 Windows 上執行）。

    python build_engines.py            預設 FP16
    python build_engines.py --fp32     run_ai.py 檢查不過時改用 FP32 重建

輸出到 ai_trt\\engines\\（不會動到 models\\ 和 RX_release\\ 裡原本的檔案）：
    realesr_320x240_fp16.engine   Real-ESRGAN（realesr-general-x4v3），輸入 1x3x240x320 → 輸出 1x3x960x1280
    rife_320x192_fp16.engine      RIFE（flownet），imgs 1x6x192x320（180 補到 32 的倍數）、timestep 1
engine 綁定 TensorRT 版本與顯卡型號，換電腦或升級 TensorRT 要重建。
需要：tensorrt（Python 套件，跑 RX 程式的環境應該已經有）
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.normpath(os.path.join(HERE, '..', '..', 'models'))
ENG = os.path.join(HERE, 'engines')

SPECS = {
    'realesr': dict(onnx='realesr-general-x4v3.onnx', shapes={'input': (1, 3, 240, 320)}, tag='320x240'),
    'rife': dict(onnx='flownet.onnx', shapes={'imgs': (1, 6, 192, 320), 'timestep': (1,)}, tag='320x192'),
}


def build(trt, name, fp16):
    sp = SPECS[name]
    onnx_path = os.path.join(MODELS, sp['onnx'])
    out = os.path.join(ENG, f"{name}_{sp['tag']}_{'fp16' if fp16 else 'fp32'}.engine")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    major = int(trt.__version__.split('.')[0])
    flags = 0 if major >= 10 else (1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print('  ', parser.get_error(i))
            sys.exit(f'[錯誤] 無法解析 {onnx_path}')
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    need = False
    for i in range(network.num_inputs):
        t = network.get_input(i)
        shp = tuple(t.shape)
        if t.is_shape_tensor:
            vol = 1
            for d in shp:
                vol *= max(d, 1)
            profile.set_shape_input(t.name, [1] * vol, [1] * vol, [1] * vol)   # RX 程式這些輸入都給 1
            need = True
            print(f'   輸入 {t.name}：shape tensor {shp}，值固定為 1')
        elif any(d < 0 for d in shp):
            s = SPECS[name]['shapes'].get(t.name)
            if s is None:
                sys.exit(f'[錯誤] {t.name} 是動態尺寸 {shp}，但沒有指定大小')
            profile.set_shape(t.name, s, s, s)
            need = True
            print(f'   輸入 {t.name}：{shp} → 固定 {s}')
        else:
            print(f'   輸入 {t.name}：{shp}')
    if need:
        config.add_optimization_profile(profile)
    t0 = time.time()
    ser = builder.build_serialized_network(network, config)
    if ser is None:
        sys.exit(f'[錯誤] {name} 建置失敗')
    os.makedirs(ENG, exist_ok=True)
    with open(out, 'wb') as f:
        f.write(ser)
    print(f'[完成] {out}（{time.time() - t0:.0f} 秒，{os.path.getsize(out) / 1e6:.1f} MB）')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fp32', action='store_true')
    ap.add_argument('--only', choices=list(SPECS))
    a = ap.parse_args()
    try:
        import tensorrt as trt
    except ImportError:
        sys.exit('[錯誤] 找不到 tensorrt。請在跑 RX 程式（rx_bridge_h265.py）的那個 Python 環境執行。')
    print(f'TensorRT {trt.__version__}；ONNX 來源：{MODELS}')
    for name in ([a.only] if a.only else SPECS):
        print(f'[{name}] 建置中（第一次可能要幾分鐘）…')
        build(trt, name, not a.fp32)


if __name__ == '__main__':
    main()
