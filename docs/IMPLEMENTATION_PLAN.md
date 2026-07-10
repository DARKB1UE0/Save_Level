# 救援等级视觉识别实现方案

## 目标

在 Windows 上用电脑摄像头完成采集、显示、推理链路测试；最终在 Ubuntu 18.04 + ROS 中订阅相机图像，发布救援等级识别结果。

## 推荐架构

1. 数据采集与标注：按 9 个标识物类别采集图片，使用 LabelImg、Roboflow 或 CVAT 标注 YOLO 格式框。
2. 模型训练：用 YOLOv5/YOLOv8 训练 9 类检测模型，导出 `best.onnx`。
3. Windows 测试：本项目使用 OpenCV DNN 加载 ONNX，避免依赖 `torch/ultralytics`，直接用电脑摄像头测试。
4. ROS 部署：Ubuntu 18.04 上保持同一个 ONNX 模型和类别配置，ROS 节点订阅 `/camera/image_raw`，发布 JSON 字符串结果和带框图像。

## 类别设计

建议训练 9 个目标类别：

- `level1_trapped_person`：废墟被困人员
- `level1_injured_person`：伤员/受伤人员标识
- `level1_fire_person`：火场人员标识
- `level2_hazard_container`：危险品/泄漏容器场景
- `level2_flood_forest`：洪涝/林地积水标识
- `level2_landslide`：山体滑坡/陡坡救援标识
- `level3_damaged_building`：受损建筑/裂缝建筑
- `level3_fire`：火灾标识
- `level3_water`：水源/供水标识

等级规则在 `config/rescue_levels.json` 中维护。默认认为 1 级优先级最高，其次 2 级、3 级。

## Windows 测试命令

```powershell
.\.venv\Scripts\python.exe .\scripts\smoke_test.py
.\.venv\Scripts\python.exe .\scripts\check_camera.py
.\.venv\Scripts\python.exe .\scripts\run_camera.py --model .\models\yolov5s.onnx --classes .\config\coco80.names
```

拿到救援等级专用模型后：

```powershell
.\.venv\Scripts\python.exe .\scripts\run_camera.py --model .\models\best.onnx --classes .\config\rescue_levels.json
```

## Ubuntu 18.04 + ROS 注意点

Ubuntu 18.04 常见 ROS 版本是 Melodic，默认 Python 生态偏 Python 2。为了减少兼容问题，生产部署优先考虑两种方式：

1. 用 C++ ROS 节点加载 OpenCV DNN 和 ONNX，最稳定。
2. 若坚持 Python3 ROS 节点，需要为 Melodic 配好 Python3 版 `rospy/cv_bridge`，或者使用独立 Python3 识别进程与 ROS 节点通信。

本仓库提供的 `scripts/ros_rescue_node.py` 是 Python3 ROS 节点模板，适合在已配置 Python3 `cv_bridge` 的环境中使用。
