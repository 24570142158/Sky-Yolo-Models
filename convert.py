"""Convert a compatible static Sky YOLO26n ONNX export to the Sky-Yolo RGB format."""
import argparse
import ast
from hashlib import sha256
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

FILENAME = "sky-1280x768-rgb.onnx"


def constants(height):
    centers, strides = [], []
    for stride in (8, 16, 32):
        y, x = np.indices((height // stride, 1280 // stride))
        centers.append(np.stack((x.ravel(), y.ravel())) + 0.5)
        strides.append(np.full((1, x.size), stride))
    grid = np.concatenate(centers, axis=1)[None]
    return {
        "tokens": np.array([1, 2, 128, height // 32 * 40]),
        "spatial": np.array([1, 128, height // 32, 40]),
        "grid": grid,
        "strides": np.concatenate(strides, axis=1),
    }


def resize_constants(graph):
    # Exporters may renumber initializers and merge identical box grids.
    original, target = constants(1280), constants(768)
    tensors = {t.name: t for t in graph.initializer}
    updates = {}
    found = set()
    for node in graph.node:
        if node.op_type == "Reshape" and "/attn/" in node.name:
            inputs = node.input[1:2]
            roles = ("tokens", "spatial")
        elif node.op_type in ("Add", "Sub", "Mul"):
            inputs = node.input
            roles = ("strides",) if node.op_type == "Mul" else ("grid",)
        else:
            continue
        for name in inputs:
            tensor = tensors.get(name)
            if tensor is None:
                continue
            for role in roles:
                expected = original[role]
                if tuple(tensor.dims) != expected.shape:
                    continue
                value = numpy_helper.to_array(tensor)
                if not np.array_equal(value, expected):
                    continue
                updates[name] = (role, value.dtype)
                found.add((node.op_type, role))
                break

    required = {("Reshape", "tokens"), ("Reshape", "spatial"),
                ("Sub", "grid"), ("Add", "grid"), ("Mul", "strides")}
    if missing := required - found:
        details = ", ".join(f"{op}/{role}" for op, role in sorted(missing))
        raise ValueError(f"原模型的形状或网格常量不匹配，已停止转换 ({details})")
    for name, (role, dtype) in updates.items():
        tensors[name].CopyFrom(numpy_helper.from_array(target[role].astype(dtype, copy=False), name))


def shape(value):
    return [d.dim_value for d in value.type.tensor_type.shape.dim]


def check_source(model):
    g = model.graph
    if len(g.input) != 1 or len(g.output) != 1:
        raise ValueError("需要单输入、单输出的 YOLO26n 检测模型")
    src, dst = g.input[0], g.output[0]
    if src.name == "rgb" and shape(src) == [1, 720, 1280, 3]:
        raise ValueError("输入已经是 RGB 版本，请选择原版 sky.onnx")
    if (src.name != "images" or src.type.tensor_type.elem_type != T.FLOAT
            or shape(src) != [1, 3, 1280, 1280]):
        raise ValueError("需要 images / float32 / [1,3,1280,1280] 静态输入")
    meta = {p.key: p.value for p in model.metadata_props}
    if meta.get("task") != "detect" or "imgsz" not in meta:
        raise ValueError("缺少 YOLO 检测模型元数据 task=detect 或 imgsz")
    try:
        names = ast.literal_eval(meta.get("names", ""))
    except (ValueError, SyntaxError) as exc:
        raise ValueError("无法解析类别元数据 names") from exc
    if (not isinstance(names, dict) or not names or set(names) != set(range(len(names)))
            or not all(isinstance(v, str) for v in names.values())):
        raise ValueError("names 必须是从 0 开始连续编号的类别字典")
    if shape(dst) != [1, 4 + len(names), 33600] or dst.type.tensor_type.elem_type != T.FLOAT:
        raise ValueError("输出与类别数不匹配，需要未集成 NMS 的静态检测头")
    return names


def build_rgb(model):
    names = check_source(model)
    g = model.graph
    resize_constants(g)

    # Some FP16 exports place this Cast after the nodes that use it.
    cast = next((n for n in g.node if n.name == "graph_input_cast0"), None)
    if cast is None or cast.op_type != "Cast" or list(cast.input) != ["images"]:
        raise ValueError("缺少兼容的 FP16 输入转换节点 graph_input_cast0")
    g.node.remove(cast)
    g.node.insert(0, cast)
    g.input[0].CopyFrom(helper.make_tensor_value_info("rgb", T.UINT8, [1, 720, 1280, 3]))
    g.output[0].type.tensor_type.shape.dim[2].dim_value = 20160
    del g.value_info[:]  # Discard stale square feature shapes before shape inference.
    for prop in model.metadata_props:
        if prop.key == "imgsz":
            prop.value = "[768, 1280]"
    for key, value in (
        ("rgb_pads", np.array([0, 0, 24, 0, 0, 0, 24, 0], dtype=np.int64)),
        ("rgb_fill", np.float32(114)),
        ("rgb_scale", np.float32(1 / 255)),
    ):
        g.initializer.append(numpy_helper.from_array(np.asarray(value), key))
    prefix = [
        helper.make_node("Cast", ["rgb"], ["rgb_f32"], name="rgb_convert", to=T.FLOAT),
        helper.make_node("Transpose", ["rgb_f32"], ["rgb_chw"], perm=[0, 3, 1, 2], name="rgb_channels"),
        helper.make_node("Pad", ["rgb_chw", "rgb_pads", "rgb_fill"], ["rgb_pad"],
                         mode="constant", name="rgb_letterbox"),
        helper.make_node("Mul", ["rgb_pad", "rgb_scale"], ["images"], name="rgb_normalize"),
    ]
    for node in reversed(prefix):
        g.node.insert(0, node)
    model.metadata_props.add(key="capture_input", value="RGB uint8 [1,720,1280,3], top and bottom pad 24")
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString(), names


def convert(source, output):
    if source.suffix.lower() != ".onnx" or output.suffix.lower() != ".onnx":
        raise ValueError("请选择 .onnx 文件，训练权重 .pt 需要先导出")
    if source.resolve() == output.resolve() or (output.exists() and source.samefile(output)):
        raise ValueError("输入和输出不能是同一个文件")
    model = onnx.load(source, load_external_data=False)
    if any(t.data_location == T.EXTERNAL for t in model.graph.initializer):
        raise ValueError("需要权重内嵌的单文件 ONNX 模型")
    data, names = build_rgb(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder) / FILENAME
        stage.write_bytes(data)
        try:
            if os.name == "nt":
                stage.rename(output)
            else:
                os.link(stage, output)
        except FileExistsError:
            if not output.is_file() or output.read_bytes() != data:
                raise FileExistsError(f"已有不同文件，请另选输出路径，已保留 {output}") from None
            print("已有相同模型，无需重复写入。")
    print(f"输出文件  {output.absolute()}")
    print(f"检测类别  {len(names)} 类  {', '.join(names.values())}")
    print(f"RGB uint8 [1,720,1280,3] -> float32 [1,{4 + len(names)},20160]")
    print(f"SHA-256   {sha256(data).hexdigest()}")


def choose_file():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    try:
        path = filedialog.askopenfilename(title="选择原版 YOLO26n 模型",
                                          filetypes=[("ONNX", "*.onnx")])
        return Path(path) if path else None
    finally:
        root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, help="原版 sky.onnx，省略时弹出选择窗口")
    parser.add_argument("-o", "--output", type=Path, help="输出文件，默认写到输入模型旁边")
    args = parser.parse_args()
    try:
        source = args.source or choose_file()
        if source is not None:
            convert(source, args.output or source.with_name(FILENAME))
    except Exception as exc:
        print(f"转换失败  {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
