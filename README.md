# 救援等级视觉识别模块

本项目用于实现救援等级视觉识别。当前开发测试环境是 Windows，使用电脑摄像头；最终运行环境计划为 Ubuntu 18.04 + ROS。

当前优先方案已经调整为：

```text
摄像头画面 -> OpenCV 模板匹配 -> 识别 9 张固定标准图 -> 映射为 1/2/3 级救援等级
```

因为现在只需要识别 9 张固定、清晰、干扰较少的图像，模板匹配比训练 YOLO 更轻、更快，也更容易在 Ubuntu 18.04 + ROS 上部署。YOLO 训练方案保留为备选：只有在角度变化大、遮挡多、光照变化严重、背景复杂时再升级。

## 项目目录

```text
.
+-- README.md
+-- config
|   +-- coco80.names
|   +-- rescue_levels.json
|   +-- template_rescue_levels.json
+-- models
|   +-- yolov5s.onnx
+-- scripts
|   +-- check_camera.py
|   +-- run_camera.py
|   +-- run_template_camera.py
|   +-- ros_rescue_node.py
|   +-- ros_template_rescue_node.py
|   +-- smoke_test.py
+-- src
|   +-- rescue_vision
|       +-- camera.py
|       +-- detector.py
|       +-- levels.py
|       +-- template_matcher.py
+-- templates
    +-- README.md
```

## 9 个识别类别

| 类别名 | 中文含义 | 救援等级 |
|---|---|---:|
| `level1_trapped_person` | 废墟被困人员 | 1 |
| `level1_injured_person` | 伤员/受伤人员标识 | 1 |
| `level1_fire_person` | 火场人员标识 | 1 |
| `level2_hazard_container` | 危险品/泄漏容器场景 | 2 |
| `level2_flood_forest` | 洪涝/林地积水标识 | 2 |
| `level2_landslide` | 山体滑坡/陡坡救援标识 | 2 |
| `level3_damaged_building` | 受损建筑/裂缝建筑 | 3 |
| `level3_fire` | 火灾标识 | 3 |
| `level3_water` | 水源/供水标识 | 3 |

模板匹配映射文件：

```text
config/template_rescue_levels.json
```

YOLO 备选映射文件：

```text
config/rescue_levels.json
```

## 准备 9 张模板图片

把 9 张标准图裁剪成单独图片，放到：

```text
templates
```

文件名必须和配置一致：

```text
templates/level1_trapped_person.png
templates/level1_injured_person.png
templates/level1_fire_person.png
templates/level2_hazard_container.png
templates/level2_flood_forest.png
templates/level2_landslide.png
templates/level3_damaged_building.png
templates/level3_fire.png
templates/level3_water.png
```

裁剪建议：

- 只裁剪标识或目标图像本体，尽量不要带标题、页码、表格线和大面积背景。
- 图片要清晰、正对、无遮挡。
- 如果实际识别的是屏幕显示图，模板最好从同一套屏幕图片裁剪。
- 如果实际识别的是打印纸，模板最好来自打印纸拍摄或扫描图。
- 程序已做多尺度匹配，可以适应一定距离变化。

## Windows 摄像头模板识别

先检查摄像头：

```powershell
.\.venv\Scripts\python.exe .\scripts\check_camera.py
```

运行实时模板识别：

```powershell
.\.venv\Scripts\python.exe .\scripts\run_template_camera.py --template-dir .\templates --config .\config\template_rescue_levels.json
```

默认摄像头分辨率为 `640x480`，并且每 2 帧做一次模板匹配以保证预览流畅。模板匹配本质上会对多张模板、多种尺度做全画面搜索，分辨率越高、尺度越多，帧率越低。

如果需要更快，可以降低分辨率、减少尺度或增加跳帧：

```powershell
.\.venv\Scripts\python.exe .\scripts\run_template_camera.py --width 320 --height 240 --scales 0.85,1.0,1.15 --match-every 3
```

如果识别距离变化很大，可以增加尺度，但帧率会下降：

```powershell
.\.venv\Scripts\python.exe .\scripts\run_template_camera.py --scales 0.55,0.7,0.85,1.0,1.15,1.3,1.5 --match-every 1
```

如果实际识别时图像颜色会变化，优先使用边缘匹配，让程序主要看轮廓而不是颜色：

```powershell
.\.venv\Scripts\python.exe .\scripts\run_template_camera.py --edges --threshold 0.55 --scales 0.85,1.0,1.15 --match-every 2
```

颜色变化场景的建议：

- 轻微变色：默认灰度匹配通常还能工作，因为程序已经转灰度并做了亮度均衡。
- 明显变色但轮廓不变：使用 `--edges`，阈值可先从 `0.55` 到 `0.65` 调试。
- 同一图标有多套颜色：为同一类别准备多张模板，并在 `config/template_rescue_levels.json` 中添加多条配置。
- 颜色和图案都会变：模板匹配会变得不稳，建议升级到 ORB/SIFT 特征匹配，或使用 ArUco/二维码辅助识别。

如果颜色变化明显、轻微旋转或距离变化也存在，建议改用 ORB 特征匹配：

```powershell
.\.venv\Scripts\python.exe .\scripts\run_orb_camera.py --template-dir .\templates --config .\config\template_rescue_levels.json
```

ORB 调参示例：

```powershell
.\.venv\Scripts\python.exe .\scripts\run_orb_camera.py --min-good 16 --min-inliers 10 --ratio 0.78 --min-score 0.10
```

参数含义：

- `--min-good`：通过初筛的匹配点数量，越低越容易识别，但误识别风险越高。
- `--min-inliers`：通过 RANSAC 几何验证的点数量，越高越严格。
- `--ratio`：特征匹配比例测试阈值，`0.70` 更严格，`0.80` 更宽松。
- `--features`：ORB 特征点上限，增大可能更稳，但会更慢。
- `--min-score`：最终得分阈值，低于该值会被丢弃，可减少少量点凑出来的误识别。
- `--min-box-area`：匹配框占整帧面积的最小比例，可过滤很小的乱跳框。

如果识别不到，可以稍微放宽：

```powershell
.\.venv\Scripts\python.exe .\scripts\run_orb_camera.py --min-good 12 --min-inliers 8 --ratio 0.82 --min-score 0.08
```

如果误识别较多，可以收紧：

```powershell
.\.venv\Scripts\python.exe .\scripts\run_orb_camera.py --min-good 22 --min-inliers 14 --ratio 0.72 --min-score 0.12
```

如果图像中有大色块、纹理少、特征点少，ORB 容易出现框乱跳。建议使用更稳定的过滤参数：

```powershell
.\.venv\Scripts\python.exe .\scripts\run_orb_camera.py --min-good 16 --min-inliers 10 --ratio 0.78 --min-score 0.12 --min-box-area 0.03 --max-aspect-error 0.50 --confirm-frames 3 --hold-frames 8 --debug
```

这些参数的作用：

- `--max-aspect-error`：限制识别框宽高比例必须接近模板，避免错误点拼出奇怪框。
- `--confirm-frames`：同一类别连续命中 N 次后才输出，减少单帧误识别。
- `--hold-frames`：短时间保留上一次稳定结果，减少画面抖动。
- `--min-box-area`：目标框太小则丢弃，避免角落里的随机小框。

如果模板本身是大色块、缺少文字/边角/纹理，ORB 不是最合适的方法。可以优先尝试：

- 用 `run_template_camera.py --edges` 做边缘模板匹配。
- 重新裁剪模板，保留边框、文字、图案细节，不要只保留纯色区域。
- 在标识图旁边增加 ArUco 或二维码，这是工程上最稳定的方案。

只跑一帧并输出 JSON：

```powershell
.\.venv\Scripts\python.exe .\scripts\run_template_camera.py --template-dir .\templates --config .\config\template_rescue_levels.json --frames 1 --no-window
```

如果识别不到但画面清楚，可以降低阈值：

```powershell
.\.venv\Scripts\python.exe .\scripts\run_template_camera.py --threshold 0.65
```

如果误识别较多，可以提高阈值：

```powershell
.\.venv\Scripts\python.exe .\scripts\run_template_camera.py --threshold 0.82
```

光照变化明显时可尝试边缘匹配：

```powershell
.\.venv\Scripts\python.exe .\scripts\run_template_camera.py --edges
```

输出示例：

```json
{
  "rescue_level": {
    "level": 2,
    "label": "2级救援等级",
    "matched": [
      {
        "name": "level2_landslide",
        "label": "山体滑坡/陡坡救援标识",
        "level": 2,
        "score": 0.86
      }
    ]
  }
}
```

## 模板匹配适用范围

适合：

- 目标固定，只有 9 张清晰图。
- 背景干扰较少。
- 摄像头基本正对目标。
- 目标不会严重变形或遮挡。

可能不稳定：

- 摄像头角度倾斜很大。
- 目标被遮挡。
- 反光、弱光或过曝严重。
- 目标在画面里太小。
- 背景里有很多相似图案。

如果模板匹配不够稳定，优先尝试固定摄像头位置、限制识别区域、补充不同角度模板、调整阈值。仍不够时再考虑 YOLO。

## ROS 部署思路

Ubuntu 18.04 + ROS 端的详细环境配置见：

```text
docs/UBUNTU18_ROS_SETUP.md
```

模板匹配部署链路：

```text
相机节点 -> /camera/image_raw -> 模板匹配识别节点 -> /rescue_vision/result
                                           -> /rescue_vision/annotated
```

已提供 Python ROS 节点模板：

```text
scripts/ros_template_rescue_node.py
```

运行示例：

```bash
rosrun your_package ros_template_rescue_node.py \
  _template_dir:=/path/to/templates \
  _config:=/path/to/template_rescue_levels.json \
  _image_topic:=/camera/image_raw \
  _threshold:=0.72
```

发布内容：

- `~result`：`std_msgs/String`，JSON 格式，包含救援等级、匹配类别、分数和框位置。
- `~annotated`：`sensor_msgs/Image`，带匹配框的调试图像。

Ubuntu 18.04 + ROS Melodic 上建议尽量使用系统 OpenCV 或稳定的 Python3 OpenCV 环境。模板匹配方案不依赖 PyTorch、Ultralytics 或 GPU。

## YOLO 备选方案

当前 `models/yolov5s.onnx` 只是 COCO 通用测试模型，用于验证 OpenCV DNN 推理链路，不具备救援等级识别能力。

如果后续必须升级到 YOLO，需要：

1. 为 9 类救援标识采集真实摄像头数据。
2. 使用 YOLO 格式标注目标框。
3. 训练 YOLOv5 或 YOLOv8。
4. 导出 `best.onnx`。
5. 放到 `models/best.onnx`。
6. 使用 `scripts/run_camera.py` 测试。

YOLO 摄像头测试命令：

```powershell
.\.venv\Scripts\python.exe .\scripts\run_camera.py --model .\models\best.onnx --classes .\config\rescue_levels.json
```

Ubuntu 18.04 上如果使用 OpenCV DNN 部署，YOLOv5 导出的 ONNX 通常比更复杂的新模型更稳，建议导出时使用 `opset=12` 和 `imgsz=640`。

## 环境状态

当前 Windows 测试环境已经有：

- `.venv`
- `numpy`
- `opencv-python`
- `models/yolov5s.onnx`
- `scripts/check_camera.py`
- `scripts/run_camera.py`

现在项目重点是模板匹配方案，YOLO 只保留为备选路线。
