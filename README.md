# Sky-Yolo Models

本仓库通过 [GitHub Releases](https://github.com/24570142158/Sky-yolo-models/releases) 发布《光·遇》目标检测模型。模型可识别 6 类目标，输入尺寸固定为 **1280 × 1280**。实时检测、单图推理和 Python 接口见 [Sky-Yolo](https://github.com/24570142158/Sky-Yolo)。

## 下载与使用

| 版本 | 模型文件 | 大小 | 格式 |
| --- | --- | --- | --- |
| [v1.0.0](https://github.com/24570142158/Sky-yolo-models/releases/tag/v1.0.0) | [下载 sky.onnx](https://github.com/24570142158/Sky-yolo-models/releases/download/v1.0.0/sky.onnx) | 5.00 MiB | ONNX |

- **自动下载**：按 [Sky-Yolo 运行说明](https://github.com/24570142158/Sky-Yolo#独立运行) 启动程序。首次推理时，如果缺少 `sky.onnx`，程序会下载 v1.0.0 并校验 SHA-256。
- **离线使用**：提前下载 `sky.onnx`，放到 Sky-Yolo 代码仓库根目录，与 `detect.py` 同级。程序会直接使用已有文件，不会自动覆盖。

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

## 模型输入与输出

| 方向 | 张量名称 | 数据类型 | 形状 | 含义 |
| --- | --- | --- | --- | --- |
| 输入 | `images` | `float32` | `[1, 3, 1280, 1280]` | 单张 RGB 图像，按 NCHW 排列 |
| 输出 | `output0` | `float32` | `[1, 10, 33600]` | 33,600 个候选框，每个框包含 4 个位置参数和 6 个类别分数 |

### 图像预处理

1. 等比例缩放原图，令长边为 1280 像素，居中放置并用 RGB `(114, 114, 114)` 补齐到 1280 × 1280。以 1920 × 1080 的游戏画面为例，缩放后为 1280 × 720，上下各补 280 像素。
2. 将图像按 RGB 通道顺序排列，转换为 `float32`，像素值除以 255，再整理为 NCHW 格式。

### 检测框解码

`output0[0, :, i]` 表示第 `i` 个候选框。前 4 个值依次为中心点横坐标、中心点纵坐标、宽度和高度。后 6 个值按上表的类别 ID 排列，最高分对应预测类别及其置信度。

[配套推理代码](https://github.com/24570142158/Sky-Yolo/blob/main/detect.py) 默认使用 `0.25` 的置信度阈值筛选候选框，再按类别执行非极大值抑制（NMS），IoU 阈值为 `0.50`。最后减去补边偏移，再除以缩放比例，将检测框映射回原图。

## 文件校验

手动下载后，在 `sky.onnx` 所在目录打开 PowerShell，运行以下命令查看 SHA-256。

```powershell
Get-FileHash -LiteralPath .\sky.onnx -Algorithm SHA256
```

v1.0.0 的校验值如下，比较时可忽略字母大小写。

```text
9277f27fc17fa0ca4284190e0e03027b1f73a5a72de0b5b971675ab0f2063a56
```
