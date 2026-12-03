"""Build TensorRT FP16 engines for Real-ESRGAN (x4v3) and RIFE (flownet) on RTX 2060."""

import os
import onnx
from onnxconverter_common import float16
import tensorrt as trt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
MODELS_DIR = os.path.join(REPO_ROOT, "models")


def prepare_realesr_320x180_onnx(src_onnx: str, dst_onnx: str, fp16: bool = True) -> str:
    """Create a 320x180 -> 1280x720 ONNX variant of realesr-general-x4v3."""
    model = onnx.load(src_onnx)
    for inp in model.graph.input:
        dims = inp.type.tensor_type.shape.dim
        dims[0].dim_value = 1
        dims[1].dim_value = 3
        dims[2].dim_value = 180
        dims[3].dim_value = 320
    for out in model.graph.output:
        dims = out.type.tensor_type.shape.dim
        dims[0].dim_value = 1
        dims[1].dim_value = 3
        dims[2].dim_value = 720
        dims[3].dim_value = 1280
    del model.graph.value_info[:]
    if fp16:
        model = float16.convert_float_to_float16(
            model,
            keep_io_types=True,
            op_block_list=list(float16.DEFAULT_OP_BLOCK_LIST) + ["Resize"],
        )
    onnx.save(model, dst_onnx)
    return dst_onnx


def _prune_graph_to_outputs(model: onnx.ModelProto, keep_outputs: tuple[str, ...]):
    """Keep only nodes/inputs/initializers needed to compute keep_outputs."""
    kept = [o for o in model.graph.output if o.name in keep_outputs]
    del model.graph.output[:]
    model.graph.output.extend(kept)

    needed = set(keep_outputs)
    prod_map = {out: node for node in model.graph.node for out in node.output}
    queue = list(keep_outputs)
    keep_nodes = set()
    while queue:
        name = queue.pop()
        node = prod_map.get(name)
        if node is not None and id(node) not in keep_nodes:
            keep_nodes.add(id(node))
            for inp in node.input:
                if inp and inp not in needed:
                    needed.add(inp)
                    queue.append(inp)

    new_nodes = [n for n in model.graph.node if id(n) in keep_nodes]
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)

    new_inits = [i for i in model.graph.initializer if i.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(new_inits)

    new_inputs = [i for i in model.graph.input if i.name in needed]
    del model.graph.input[:]
    model.graph.input.extend(new_inputs)


def prepare_flownet_fp16_onnx(src_onnx: str, dst_onnx: str, keep_outputs=("2787",)) -> str:
    """Convert flownet.onnx to FP16 (pruning unused outputs/nodes, keeping I/O float32)."""
    model = onnx.load(src_onnx)
    _prune_graph_to_outputs(model, keep_outputs)
    for n in model.graph.node:
        if n.op_type == "Cast":
            for a in n.attribute:
                if a.name == "to" and a.i == 1:
                    a.i = 10  # TensorProto.FLOAT16
    model_fp16 = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=list(float16.DEFAULT_OP_BLOCK_LIST),
        check_fp16_ready=False,
    )
    onnx.save(model_fp16, dst_onnx)
    return dst_onnx


def build_engine(onnx_path: str, engine_path: str, profiles=None, workspace_gb: float = 2.0):
    """Parse ONNX and serialize a TensorRT engine."""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    explicit_flag = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
    network = (
        builder.create_network(1 << int(explicit_flag))
        if explicit_flag is not None
        else builder.create_network()
    )
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"[TRT Parse Error] {parser.get_error(i)}")
            raise RuntimeError(f"Failed to parse {onnx_path}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    if hasattr(trt.BuilderFlag, "FP16") and getattr(builder, "platform_has_fast_fp16", False):
        config.set_flag(trt.BuilderFlag.FP16)

    if profiles:
        for prof_shapes in profiles:
            profile = builder.create_optimization_profile()
            for name, (min_s, opt_s, max_s) in prof_shapes.items():
                profile.set_shape(name, min_s, opt_s, max_s)
            config.add_optimization_profile(profile)

    print(f"[TRT] Building {os.path.basename(engine_path)}...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"Failed to build engine for {onnx_path}")
    with open(engine_path, "wb") as f:
        f.write(serialized)
    size_mb = os.path.getsize(engine_path) / (1024 * 1024)
    print(f"[TRT] Saved {engine_path} ({size_mb:.2f} MB)")


def main():
    sr_src = os.path.join(MODELS_DIR, "realesr-general-x4v3.onnx")
    sr_320_fp16_onnx = os.path.join(MODELS_DIR, "realesr-general-x4v3_320x180_fp16.onnx")
    sr_320_fp16_engine = os.path.join(MODELS_DIR, "realesr-general-x4v3_320x180_fp16.engine")

    if not os.path.exists(sr_320_fp16_engine):
        prepare_realesr_320x180_onnx(sr_src, sr_320_fp16_onnx, fp16=True)
        build_engine(sr_320_fp16_onnx, sr_320_fp16_engine)
    else:
        print(f"[TRT] Skipping existing {sr_320_fp16_engine}")

    rife_src = os.path.join(MODELS_DIR, "flownet.onnx")
    rife_fp16_onnx = os.path.join(MODELS_DIR, "flownet_fp16.onnx")
    prepare_flownet_fp16_onnx(rife_src, rife_fp16_onnx)

    # RIFE engine for 320x180 (padded to 320x192, multiple of 64)
    rife_320_engine = os.path.join(MODELS_DIR, "flownet_320x192_fp16.engine")
    if not os.path.exists(rife_320_engine):
        build_engine(
            rife_fp16_onnx,
            rife_320_engine,
            profiles=[{
                "imgs": ((1, 6, 192, 320), (1, 6, 192, 320), (1, 6, 192, 320)),
                "timestep": ((1,), (1,), (1,)),
            }],
        )
    else:
        print(f"[TRT] Skipping existing {rife_320_engine}")

    # RIFE engine for 1280x720 (padded to 1280x768, multiple of 64)
    rife_720_engine = os.path.join(MODELS_DIR, "flownet_1280x768_fp16.engine")
    if not os.path.exists(rife_720_engine):
        build_engine(
            rife_fp16_onnx,
            rife_720_engine,
            profiles=[{
                "imgs": ((1, 6, 768, 1280), (1, 6, 768, 1280), (1, 6, 768, 1280)),
                "timestep": ((1,), (1,), (1,)),
            }],
        )
    else:
        print(f"[TRT] Skipping existing {rife_720_engine}")


    # RIFE flow+mask engine for 320x180 (padded to 320x192) -> outputs flow + mask logits
    rife_flow_onnx = os.path.join(MODELS_DIR, "flownet_flow_fp16.onnx")
    rife_flow_engine = os.path.join(MODELS_DIR, "flownet_320x192_flow_fp16.engine")
    if not os.path.exists(rife_flow_engine):
        prepare_flownet_fp16_onnx(
            rife_src,
            rife_flow_onnx,
            keep_outputs=("onnx::Slice_2553", "onnx::Sigmoid_2552"),
        )
        build_engine(
            rife_flow_onnx,
            rife_flow_engine,
            profiles=[{
                "imgs": ((1, 6, 192, 320), (1, 6, 192, 320), (1, 6, 192, 320)),
                "timestep": ((1,), (1,), (1,)),
            }],
        )
    else:
        print(f"[TRT] Skipping existing {rife_flow_engine}")


if __name__ == "__main__":
    main()
