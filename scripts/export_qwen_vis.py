#!/usr/bin/env python3
"""在标准 Qwen2.5-0.5B-Instruct INT8 ONNX 基础上暴露可视化所需的中间张量。

新增输出（每个张量形状为 [batch, 14, seq, past+seq]）：
  layer_{i}_attn          未缩放的 Q*K^T（RoPE 之后）= MatMul_output_0 * 1/(s1*s2)
  layer_{i}_attn_masked   缩放 + 因果掩码后的分数
  layer_{i}_attn_softmax  softmax 概率
以及：
  linear_output           [batch, 1, 151936]，最后一个位置的 logits

依赖：pip install onnx numpy
"""
import argparse
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

NUM_LAYERS = 24
NUM_HEADS = 14
VOCAB = 151936

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        default=os.path.join(
            HERE, "model", "onnx-community", "Qwen2.5-0.5B-Instruct", "onnx", "model_quantized.onnx"
        ),
        help="Qwen2.5-0.5B-Instruct INT8 ONNX 输入路径",
    )
    parser.add_argument(
        "--dst",
        default=os.path.join(
            PROJECT_ROOT, "static", "model-qwen", "qwen2.5-0.5b-instruct-vis-int8.onnx"
        ),
        help="带可视化输出的 ONNX 保存路径",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.isfile(args.src):
        raise SystemExit(f"source model not found: {args.src}")

    dst_dir = os.path.dirname(os.path.abspath(args.dst))
    os.makedirs(dst_dir, exist_ok=True)

    model = onnx.load(args.src)
    graph = model.graph
    inits = {i.name: i for i in graph.initializer}
    existing_outputs = {o.name for o in graph.output}
    existing_vi = {v.name: v for v in graph.value_info}

    # 缩放系数：Q 与 K 各乘 sqrt(1/sqrt(d_k))，故 MatMul 输出 = QK^T / 8
    s1 = numpy_helper.to_array(inits["/model/layers.0/self_attn/Sqrt_1_output_0"]).reshape(())
    s2 = numpy_helper.to_array(inits["/model/layers.0/self_attn/Sqrt_2_output_0"]).reshape(())
    inv_scale = np.float32(1.0 / (np.float32(s1) * np.float32(s2)))
    print(f"scale1={s1} scale2={s2} inv_scale={inv_scale}")

    graph.initializer.append(
        helper.make_tensor("qwen_attn_inv_scale", TensorProto.FLOAT, [], [float(inv_scale)])
    )

    new_nodes = []
    new_outputs = []
    attn_shape = ["batch_size", NUM_HEADS, "sequence_length", "past_sequence_length + 1"]

    for i in range(NUM_LAYERS):
        prefix = f"/model/layers.{i}/self_attn/"
        scaled = prefix + "MatMul_output_0"
        masked = prefix + "Add_3_output_0"
        softmax = prefix + "Softmax_output_0"
        for t in (scaled, masked, softmax):
            if t not in existing_vi:
                raise RuntimeError(f"missing value_info for {t}")

        raw_out = f"layer_{i}_attn"
        masked_out = f"layer_{i}_attn_masked"
        softmax_out = f"layer_{i}_attn_softmax"

        new_nodes.append(
            helper.make_node(
                "Mul",
                [scaled, "qwen_attn_inv_scale"],
                [raw_out],
                name=f"/export/layer_{i}_attn_unscale",
            )
        )
        new_nodes.append(
            helper.make_node(
                "Identity", [masked], [masked_out], name=f"/export/layer_{i}_attn_masked_id"
            )
        )
        new_nodes.append(
            helper.make_node(
                "Identity", [softmax], [softmax_out], name=f"/export/layer_{i}_attn_softmax_id"
            )
        )
        for name in (raw_out, masked_out, softmax_out):
            new_outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, attn_shape))

    # 末位 logits -> linear_output [batch, 1, VOCAB]
    logits_type = next(o for o in graph.output if o.name == "logits").type.tensor_type.elem_type
    assert logits_type == TensorProto.FLOAT, logits_type
    graph.initializer.extend(
        [
            helper.make_tensor("qwen_seq_axis", TensorProto.INT64, [], [1]),
            helper.make_tensor("qwen_one", TensorProto.INT64, [], [1]),
            helper.make_tensor("qwen_unsqueeze_axis", TensorProto.INT64, [1], [1]),
        ]
    )
    new_nodes.extend(
        [
            helper.make_node("Shape", ["logits"], ["/export/logits_shape"], name="/export/logits_shape"),
            helper.make_node(
                "Gather",
                ["/export/logits_shape", "qwen_seq_axis"],
                ["/export/seq_len"],
                name="/export/seq_len",
                axis=0,
            ),
            helper.make_node(
                "Sub",
                ["/export/seq_len", "qwen_one"],
                ["/export/last_idx"],
                name="/export/last_idx",
            ),
            helper.make_node(
                "Gather",
                ["logits", "/export/last_idx"],
                ["/export/last_logits"],
                name="/export/last_logits",
                axis=1,
            ),
            helper.make_node(
                "Unsqueeze",
                ["/export/last_logits", "qwen_unsqueeze_axis"],
                ["linear_output"],
                name="/export/linear_output",
            ),
        ]
    )
    new_outputs.append(
        helper.make_tensor_value_info(
            "linear_output", TensorProto.FLOAT, ["batch_size", 1, VOCAB]
        )
    )

    graph.node.extend(new_nodes)
    for vi in new_outputs:
        if vi.name in existing_outputs:
            raise RuntimeError(f"duplicate output {vi.name}")
        graph.output.append(vi)

    print(f"nodes: {len(graph.node)}, outputs: {len(graph.output)}")
    onnx.checker.check_model(model)
    print("checker ok, saving", args.dst)
    onnx.save(model, args.dst)
    print("saved bytes:", os.path.getsize(args.dst))


if __name__ == "__main__":
    main()
