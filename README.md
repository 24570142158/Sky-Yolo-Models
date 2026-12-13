# Sky-Yolo Models

本仓库通过 [GitHub Releases](https://github.com/24570142158/Sky-yolo-models/releases) 发布《光·遇》目标检测模型。v1.1.0 可识别 7 类目标，输入尺寸固定为 **1280 × 1280**。实时检测、单图推理和 Python 接口见 [Sky-Yolo](https://github.com/24570142158/Sky-Yolo)。

## 下载与使用

| 版本 | 模型文件 | 类别数 | 输出形状 |
| --- | --- | --- | --- |
| [v1.1.0](https://github.com/24570142158/Sky-yolo-models/releases/tag/v1.1.0) | [下载 sky.onnx](https://github.com/24570142158/Sky-yolo-models/releases/download/v1.1.0/sky.onnx) | 7（新增玩家） | `[1, 11, 33600]` |
| [v1.0.0](https://github.com/24570142158/Sky-yolo-models/releases/tag/v1.0.0) | [下载 sky.onnx](https://github.com/24570142158/Sky-yolo-models/releases/download/v1.0.0/sky.onnx) | 6 | `[1, 10, 33600]` |

**使用 v1.1.0** 请下载上表中的新版 `sky.onnx`，放到 [Sky-Yolo](https://github.com/24570142158/Sky-Yolo) 根目录，与 `detect.py` 同级。如果已有同名文件，可先将旧文件改名备份。重启推理程序后即可使用新版。

[Sky-Yolo 的自动下载逻辑](https://github.com/24570142158/Sky-Yolo/blob/9911a6ccf8062b8f336765593a9c6357374aa777/detect.py) 在缺少本地模型时下载 v1.0.0，不会覆盖已有的 `sky.onnx`。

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
| 6 | `player` | 玩家（v1.1.0 新增） |

## v1.1.0 模型输入与输出

| 方向 | 张量名称 | 数据类型 | 形状 | 含义 |
| --- | --- | --- | --- | --- |
| 输入 | `images` | `float32` | `[1, 3, 1280, 1280]` | 单张 RGB 图像，按 NCHW 排列 |
| 输出 | `output0` | `float32` | `[1, 11, 33600]` | 33,600 个候选框，每个框包含 4 个位置参数和 7 个类别分数 |

### 图像预处理

1. 等比例缩放原图，令长边为 1280 像素，居中放置并用 RGB `(114, 114, 114)` 补齐到 1280 × 1280。以 1920 × 1080 的游戏画面为例，缩放后为 1280 × 720，上下各补 280 像素。
2. 将图像按 RGB 通道顺序排列，转换为 `float32`，像素值除以 255，再整理为 NCHW 格式。

### 检测框解码

`output0[0, :, i]` 表示第 `i` 个候选框。前 4 个值依次为中心点横坐标、中心点纵坐标、宽度和高度。后 7 个值按上表的类别 ID 排列，最高分对应预测类别及其置信度。

[配套推理代码](https://github.com/24570142158/Sky-Yolo/blob/main/detect.py) 默认使用 `0.25` 的置信度阈值筛选候选框，再按类别执行非极大值抑制（NMS），IoU 阈值为 `0.50`。最后减去补边偏移，再除以缩放比例，将检测框映射回原图。

## 文件校验

手动下载后，在 `sky.onnx` 所在目录打开 PowerShell，运行以下命令查看 SHA-256。

```powershell
Get-FileHash -LiteralPath .\sky.onnx -Algorithm SHA256
```

v1.1.0（5,244,501 字节）

```text
5f9cf1b1b8c72a50ee65bdebdd78e2913dd29fa73688f9f316142e2c1f7eb198
```

v1.0.0（5,243,973 字节）

```text
9277f27fc17fa0ca4284190e0e03027b1f73a5a72de0b5b971675ab0f2063a56
```
