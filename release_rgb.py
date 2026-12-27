"""Check release assets without ML dependencies. Only --publish can write to GitHub."""
import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

START = "<!-- sky-rgb:start -->"
END = "<!-- sky-rgb:end -->"
API = "repos/{owner}/{repo}/releases"


def gh(*args, data=None):
    return subprocess.check_output(["gh", *args], input=data)


def releases(tag):
    pages = json.loads(gh("api", API + "?per_page=100", "--paginate", "--slurp"))
    items = [r for page in pages for r in page if not r["draft"] and
             (not tag or r["tag_name"] == tag)]
    if tag and not items:
        raise ValueError("未找到指定的已发布版本")
    return reversed(items)


def digest(asset):
    value = asset.get("digest") or ""
    if asset["state"] != "uploaded" or not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
        raise ValueError(f"{asset['name']} 尚未上传完成或缺少 SHA-256")
    return value.split(":")[1]


def notes(source, rgb):
    return "\n".join([
        START, "## RGB 模型", "",
        f"下载 [`{rgb['name']}`]({rgb['browser_download_url']})，"
        "使用 Sky-Yolo 时请将文件改名为 `sky-1280x768-rgb.onnx`。",
        "", "输入为 RGB `uint8 [1, 720, 1280, 3]`，模型内部上下各补 24 行。",
        "", "| 文件 | SHA-256 |", "| --- | --- |",
        f"| `sky.onnx` | `{digest(source)}` |",
        f"| `{rgb['name']}` | `{digest(rgb)}` |", END,
    ])


def section(body):
    if START not in body and END not in body:
        return ""
    if body.count(START) != 1 or body.count(END) != 1 or body.index(START) > body.index(END):
        raise ValueError("RGB 说明标记异常，请检查发行说明")
    return body[body.index(START):body.index(END) + len(END)]


def plan(release):
    tag = release["tag_name"]
    models = {a["name"]: a for a in release["assets"] if a["name"].lower().endswith(".onnx")}
    if "sky.onnx" not in models:
        return None
    if not re.fullmatch(r"v?[0-9]+(?:\.[0-9]+)*(?:-[A-Za-z0-9.-]+)?", tag):
        raise ValueError("仅支持数字版本标签，例如 v2.1.5")
    name = f"sky-1280x768-rgb-{tag}.onnx"
    if models.keys() - {"sky.onnx", name}:
        print(f"{tag}: 存在其他 ONNX 模型，跳过")
        return None
    source, rgb = models["sky.onnx"], models.get(name)
    original_hash = digest(source)
    block = section(release.get("body") or "")
    if rgb:
        if block and original_hash not in block:
            raise ValueError("原版已更换，请人工核对现有 RGB 模型")
        if block and digest(rgb) not in block:
            raise ValueError("RGB 校验值已变化，禁止覆盖")
        if block and block.replace("\r\n", "\n") == notes(source, rgb):
            return None
    if release.get("immutable"):
        raise ValueError("发行版已锁定，无法添加附件")
    return source, name, rgb


def build(data, output):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from convert import build_rgb

    model = onnx.load_model_from_string(data)
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer):
        raise ValueError("需要单文件 ONNX")
    converted, labels = build_rgb(model)  # Includes full ONNX model checking.
    session = ort.InferenceSession(converted, providers=["CPUExecutionProvider"])
    if ast.literal_eval(session.get_modelmeta().custom_metadata_map["names"]) != labels:
        raise ValueError("转换后类别不一致")
    frame = np.full((1, 720, 1280, 3), 114, dtype=np.uint8)
    result, = session.run(["output0"], {"rgb": frame})
    if (result.shape != (1, 4 + len(labels), 20160) or result.dtype != np.float32
            or not np.isfinite(result).all()):
        raise ValueError("RGB 模型推理结果异常")
    output.write_bytes(converted)
    print(f"{output.name}: {len(labels)} 类，输出 {result.shape}")
    return sha256(converted).hexdigest()


def refresh(release, source):
    current = json.loads(gh("api", f"{API}/{release['id']}"))
    if current["draft"] or current["tag_name"] != release["tag_name"]:
        raise ValueError("转换期间发行状态或标签变化")
    original = next(a for a in current["assets"] if a["name"] == "sky.onnx")
    if original["id"] != source["id"] or digest(original) != digest(source):
        raise ValueError("转换期间原版模型变化")
    return current


def publish(release, source, name, rgb):
    data = gh("api", f"{API}/assets/{source['id']}", "-H", "Accept: application/octet-stream")
    if sha256(data).hexdigest() != digest(source):
        raise ValueError("原版下载校验失败")
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / name
        checksum = build(data, output)
        current = refresh(release, source)
        if not rgb:
            if not plan(current) or any(a["name"] == name for a in current["assets"]):
                raise ValueError("转换期间附件有变化，请重新检查")
            # No --clobber. GitHub rejects a conflicting upload.
            gh("release", "upload", current["tag_name"], str(output))
            current = refresh(release, source)

    # A retry can repair missing notes only if the existing bytes match a fresh build.
    uploaded = next(a for a in current["assets"] if a["name"] == name)
    if digest(uploaded) != checksum:
        raise ValueError("线上 RGB 与本次转换结果不一致，保留现有文件")
    body = current.get("body") or ""
    previous = section(body)
    updated = notes(source, uploaded)
    body = body.replace(previous, updated) if previous else (body.rstrip() + "\n\n" + updated).lstrip()
    response = json.loads(gh("api", f"{API}/{current['id']}", "-X", "PATCH", "--input", "-",
                             data=json.dumps({"body": body}).encode()))
    if plan(response) or updated not in response["body"].replace("\r\n", "\n"):
        raise ValueError("发行说明未正确更新")
    print(f"{name} SHA-256 {checksum}")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    pending = failed = False
    for release in releases(os.getenv("TARGET_TAG")):
        try:
            job = plan(release)
            if not job:
                print(f"{release['tag_name']}: 无需处理")
                continue
            pending = True
            print(f"{release['tag_name']}: 检查 {job[1]}")
            if args.publish:
                publish(release, *job)
        except Exception as exc:
            failed = True
            print(f"::error::{release['tag_name']}: {exc}")
    if args.check and os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
            print(f"pending={str(pending).lower()}", file=stream)
    # Process healthy releases even when another release needs manual review.
    if failed and (args.publish or not pending):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
