# Sky-Yolo Models

本仓库通过 [GitHub Releases](https://github.com/24570142158/Sky-Yolo-Models/releases) 发布《光·遇》目标检测模型。v2.1.5 减少了将部分先祖或地标误判为玩家的情况。模型包含 7 个类别，输入尺寸固定为 **1280 × 1280**。实时检测、单图推理和 Python 接口见 [Sky-Yolo](https://github.com/24570142158/Sky-Yolo)。

## 下载与使用

| 版本 | 原版模型 | 1280 × 768 RGB | 类别数 | 原版输出形状 |
| --- | --- | --- | --- | --- |
| [v2.1.5](https://github.com/24570142158/Sky-Yolo-Models/releases/tag/v2.1.5) | [下载 sky.onnx](https://github.com/24570142158/Sky-Yolo-Models/releases/download/v2.1.5/sky.onnx) | [下载 RGB](https://github.com/24570142158/Sky-Yolo-Models/releases/download/v2.1.5/sky-1280x768-rgb-v2.1.5.onnx) | 7（含玩家） | `[1, 11, 33600]` |
| [v2.1](https://github.com/24570142158/Sky-Yolo-Models/releases/tag/v2.1) | [下载 sky.onnx](https://github.com/24570142158/Sky-Yolo-Models/releases/download/v2.1/sky.onnx) | [下载 RGB](https://github.com/24570142158/Sky-Yolo-Models/releases/download/v2.1/sky-1280x768-rgb-v2.1.onnx) | 8（含玩家和未命名类别） | `[1, 12, 33600]` |
| [v1.2](https://github.com/24570142158/Sky-Yolo-Models/releases/tag/v1.2) | [下载 sky.onnx](https://github.com/24570142158/Sky-Yolo-Models/releases/download/v1.2/sky.onnx) | [下载 RGB](https://github.com/24570142158/Sky-Yolo-Models/releases/download/v1.2/sky-1280x768-rgb-v1.2.onnx) | 6 | `[1, 10, 33600]` |

**使用 RGB 模型** 下载对应版本的 RGB 文件，将其改名为 `sky-1280x768-rgb.onnx`，放到与 `yolo_runtime.py` 同级的目录。切换版本时请一并更换 RGB 文件。各版本的发行说明列出了原版和 RGB 版的 SHA-256。

**使用 v2.1.5** 请下载上表中的七类 `sky.onnx`，放到 [Sky-Yolo](https://github.com/24570142158/Sky-Yolo) 根目录，与 `detect.py` 同级。如果已有同名文件，可先将旧文件改名备份。在 DirectML 后端使用 `--yolo-model original` 可加载原版模型。默认的 `auto` 模式优先使用转换后的 RGB 文件。

[Sky-Yolo 的自动下载逻辑](https://github.com/24570142158/Sky-Yolo/blob/8cf039463131d9c7fece51cd23c55fee10914199/model_assets.py) 使用旧版下载地址。若自动下载失败，请从上表下载对应的 `sky.onnx`。原六类模型现为 v1.2。

## 转换为 1280 × 768 RGB 模型

下载本仓库源码和上表中的 `sky.onnx`。建议使用 Python 3.11，在仓库根目录执行 `python -m pip install -r requirements.txt`。转换离线运行，无需 GPU。

- **Windows** 下可双击 [convert.bat](convert.bat) 选择原版模型，也可以把模型拖到批处理文件上。批处理优先使用已登记的 Conda 环境 `yolo-sky`，否则使用 PATH 中的 Python。选择文件的弹窗需要 Tkinter。
- **命令行** 下可将 `sky.onnx` 放到仓库根目录，运行以下命令。

```powershell
python .\convert.py .\sky.onnx -o .\output\sky-1280x768-rgb.onnx
```

省略 `-o` 时，工具在输入文件旁生成 `sky-1280x768-rgb.onnx`。已有相同文件会直接复用，已有不同文件会停止转换。接入 Sky-Yolo 时，将生成的文件放到与 `yolo_runtime.py` 同级的目录。

[转换脚本](convert.py) 适用于与本仓库模型同结构的静态 YOLO26n FP16 单文件 ONNX。已验证 v1.2、v2.1 和 v2.1.5。脚本会检查输入输出、类别元数据、注意力层及网格常量，保留训练权重和类别。六类模型转换后仍为六类。不直接支持 `.pt`、动态尺寸或内置 NMS 的模型。

| 项目 | 转换后 |
| --- | --- |
| 输入 `rgb` | `uint8 [1, 720, 1280, 3]`，RGB 通道顺序 |
| 模型内预处理 | 转为 NCHW，上下各填充 24 行，填充值为 114，再乘以 1/255 |
| 输出 `output0` | `float32 [1, 4 + 类别数, 20160]`，仍需解码和 NMS |

映射回 1280 × 720 画面时，纵坐标需减去 24。Sky-Yolo 的 `RgbDetector` 已处理该偏移。
使用 v2.1.5 时，转换结果的 SHA-256 为 `0d2cb11d29834974139c25d537133e2d143f1dcb20f95f6261f475f800919424`。

运行 `python -B test_convert.py` 可检查转换结果和文件保护行为。测试可读取仓库根目录的 `sky.onnx`（v2.1.5）及 `sky-v1.0.0.onnx`（v1.2），缺少对应样本时会跳过。转换逻辑参考 [Sky-Yolo 的 model_assets.py](https://github.com/24570142158/Sky-Yolo/blob/8cf039463131d9c7fece51cd23c55fee10914199/model_assets.py)。

### 自动发布 RGB 模型

发布新版本时，先在草稿中上传原版 `sky.onnx`，再发布。建议从包含工作流的 `main` 创建标签。[Release RGB models](https://github.com/24570142158/Sky-Yolo-Models/actions/workflows/release-rgb.yml) 在发布或编辑发行版时检查该版本，每小时的第 13、43 分钟还会检查全部已发布版本，补处理稍后上传的附件和旧标签。也可以在 **Run workflow** 中指定标签，留空检查全部版本。

当 `sky.onnx` 是唯一的 ONNX 附件时，工作流使用 `main` 上的 [convert.py](convert.py) 转换，检查类别、输出形状并运行一次 CPU 推理，再上传 `sky-1280x768-rgb-<标签>.onnx`。原文件始终保留。若已有对应 RGB 文件和匹配的校验值，工作流会跳过该版本。若原版或 RGB 校验值发生变化，工作流会报错并保留现有附件。建议为新权重创建新版本。

## 数据集

点击下图打开 **Sky 1** 的交互预览，或在 [Ultralytics 上查看完整数据集](https://platform.ultralytics.com/eleven-shoe/datasets/sky-1)。

<a href="https://platform.ultralytics.com/embed/eleven-shoe/datasets/sky-1"><img src="https://platform.ultralytics.com/eleven-shoe/datasets/sky-1/opengraph-image-103zbc?395495d198b7e045" width="480" alt="打开 Sky 1 数据集交互预览"></a>

<details>
<summary>在网页中嵌入数据集预览</summary>

```html
<iframe src="https://platform.ultralytics.com/embed/eleven-shoe/datasets/sky-1" width="480" height="320" frameborder="0" style="border-radius:12px"></iframe>
```

</details>

## 检测类别

| 类别 ID | 模型标签（区分大小写） | 中文名称 |
| --- | --- | --- |
| 0 | `small_red_candle` | 小红蜡烛 |
| 1 | `big_red_candle` | 大红蜡烛 |
| 2 | `gold_people` | 小金人 |
| 3 | `season_candle` | 季节蜡烛 |
| 4 | `Interaction` | 交互标志 |
| 5 | `fire_candle` | 火焰蜡烛 |
| 6 | `player` | 玩家（v2.1 新增） |
| 7 | `class0` | 未命名类别（仅 v2.1） |

## v2.1.5 原版模型输入与输出

| 方向 | 张量名称 | 数据类型 | 形状 | 含义 |
| --- | --- | --- | --- | --- |
| 输入 | `images` | `float32` | `[1, 3, 1280, 1280]` | 单张 RGB 图像，按 NCHW 排列 |
| 输出 | `output0` | `float32` | `[1, 11, 33600]` | 33,600 个候选框，每个框包含 4 个位置参数和 7 个类别分数 |

### 图像预处理

1. 等比例缩放原图，令长边为 1280 像素，居中放置并用 RGB `(114, 114, 114)` 补齐到 1280 × 1280。以 1920 × 1080 的游戏画面为例，缩放后为 1280 × 720，上下各补 280 像素。
2. 将图像按 RGB 通道顺序排列，转换为 `float32`，像素值除以 255，再整理为 NCHW 格式。

### 检测框解码

`output0[0, :, i]` 表示第 `i` 个候选框。前 4 个值依次为中心点横坐标、中心点纵坐标、宽度和高度。后 7 个值按上表的类别 ID 0–6 排列，最高分对应预测类别及其置信度。

[配套推理代码](https://github.com/24570142158/Sky-Yolo/blob/main/detect.py) 默认使用 `0.25` 的置信度阈值筛选候选框，再按类别执行非极大值抑制（NMS），IoU 阈值为 `0.50`。最后减去补边偏移，再除以缩放比例，将检测框映射回原图。

## 文件校验

手动下载后，在 `sky.onnx` 所在目录打开 PowerShell，运行以下命令查看 SHA-256。

```powershell
Get-FileHash -LiteralPath .\sky.onnx -Algorithm SHA256
```

v2.1.5（5,085,232 字节）

```text
359005134bf2ff83b147fa709a18929e778c506a7db457876824eddc88788716
```

v2.1（5,244,853 字节）

```text
5eadb9137a0330122f72cb34c6de7d72157f9dc484a02931b3cf5fb213cc51e8
```

v1.2（5,243,973 字节）

```text
9277f27fc17fa0ca4284190e0e03027b1f73a5a72de0b5b971675ab0f2063a56
```
