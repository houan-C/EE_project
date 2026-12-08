"""Build TensorRT FP16 engines for 480x270 -> 1920x1080 Real-ESRGAN and mod-64 padded RIFE (512x320 & 1920x1088) on RTX 2060."""

import os
import onnx
from onnxconverter_common import float16

from STVSR.setup_trt import (
    MODELS_DIR,
    build_engine,
    prepare_flownet_fp16_onnx,
)


def prepare_realesr_480x270_onnx(src_onnx: str, dst_onnx: str, fp16: bool = True) -> str:
    """Create a 480x270 -> 1920x1080 ONNX variant of realesr-general-x4v3."""
    model = onnx.load(src_onnx)
    for inp in model.graph.input:
        dims = inp.type.tensor_type.shape.dim
        dims[0].dim_value = 1
        dims[1].dim_value = 3
        dims[2].dim_value = 270
        dims[3].dim_value = 480
    for out in model.graph.output:
        dims = out.type.tensor_type.shape.dim
        dims[0].dim_value = 1
        dims[1].dim_value = 3
        dims[2].dim_value = 1080
        dims[3].dim_value = 1920
    del model.graph.value_info[:]
    if fp16:
        model = float16.convert_float_to_float16(
            model,
            keep_io_types=True,
            op_block_list=list(float16.DEFAULT_OP_BLOCK_LIST) + ["Resize"],
        )
    onnx.save(model, dst_onnx)
    return dst_onnx


def main():
    sr_src = os.path.join(MODELS_DIR, "realesr-general-x4v3.onnx")
    sr_480_fp16_onnx = os.path.join(MODELS_DIR, "realesr-general-x4v3_480x270_fp16.onnx")
    sr_480_fp16_engine = os.path.join(MODELS_DIR, "realesr-general-x4v3_480x270_fp16.engine")

    if not os.path.exists(sr_480_fp16_engine):
        prepare_realesr_480x270_onnx(sr_src, sr_480_fp16_onnx, fp16=True)
        build_engine(sr_480_fp16_onnx, sr_480_fp16_engine, workspace_gb=2.5)
    else:
        print(f"[TRT] Skipping existing {sr_480_fp16_engine}")

    rife_src = os.path.join(MODELS_DIR, "flownet.onnx")
    rife_fp16_onnx = os.path.join(MODELS_DIR, "flownet_fp16.onnx")
    if not os.path.exists(rife_fp16_onnx):
        prepare_flownet_fp16_onnx(rife_src, rife_fp16_onnx)

    # LR RIFE: 480x270 padded mod-64 -> 512x320
    rife_480_engine = os.path.join(MODELS_DIR, "flownet_512x320_fp16.engine")
    if not os.path.exists(rife_480_engine):
        build_engine(
            rife_fp16_onnx,
            rife_480_engine,
            profiles=[{
                "imgs": ((1, 6, 320, 512), (1, 6, 320, 512), (1, 6, 320, 512)),
                "timestep": ((1,), (1,), (1,)),
            }],
            workspace_gb=2.0,
        )
    else:
        print(f"[TRT] Skipping existing {rife_480_engine}")

    # Pruned flow+mask LR RIFE: 512x320
    rife_flow_onnx = os.path.join(MODELS_DIR, "flownet_flow_fp16.onnx")
    if not os.path.exists(rife_flow_onnx):
        prepare_flownet_fp16_onnx(
            rife_src,
            rife_flow_onnx,
            keep_outputs=("onnx::Slice_2553", "onnx::Sigmoid_2552"),
        )
    rife_480_flow_engine = os.path.join(MODELS_DIR, "flownet_512x320_flow_fp16.engine")
    if not os.path.exists(rife_480_flow_engine):
        build_engine(
            rife_flow_onnx,
            rife_480_flow_engine,
            profiles=[{
                "imgs": ((1, 6, 320, 512), (1, 6, 320, 512), (1, 6, 320, 512)),
                "timestep": ((1,), (1,), (1,)),
            }],
            workspace_gb=2.0,
        )
    else:
        print(f"[TRT] Skipping existing {rife_480_flow_engine}")

    # HR RIFE: 1920x1080 padded mod-64 -> 1920x1088
    rife_1080_engine = os.path.join(MODELS_DIR, "flownet_1920x1088_fp16.engine")
    if not os.path.exists(rife_1080_engine):
        build_engine(
            rife_fp16_onnx,
            rife_1080_engine,
            profiles=[{
                "imgs": ((1, 6, 1088, 1920), (1, 6, 1088, 1920), (1, 6, 1088, 1920)),
                "timestep": ((1,), (1,), (1,)),
            }],
            workspace_gb=2.5,
        )
    else:
        print(f"[TRT] Skipping existing {rife_1080_engine}")


if __name__ == "__main__":
    main()
