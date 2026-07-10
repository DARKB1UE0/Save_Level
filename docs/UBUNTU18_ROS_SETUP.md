# Ubuntu 18.04 + ROS 环境配置方案

本项目在 Ubuntu 18.04 端优先部署 OpenCV 模板匹配方案，不依赖 GPU、PyTorch 或 Ultralytics。YOLO ONNX 只作为后续备选路线。

## 1. 推荐部署结构

```text
相机节点 -> /camera/image_raw -> 救援等级模板识别节点
                              -> /rescue_vision/result
                              -> /rescue_vision/annotated
```

核心文件：

```text
scripts/ros_template_rescue_node.py
src/rescue_vision/template_matcher.py
config/template_rescue_levels.json
templates/
```

## 2. 系统与 ROS

Ubuntu 18.04 常用 ROS 版本是 Melodic：

```bash
sudo apt update
sudo apt install -y curl gnupg lsb-release
sudo sh -c 'echo "deb http://packages.ros.org/ros/ubuntu $(lsb_release -sc) main" > /etc/apt/sources.list.d/ros-latest.list'
curl -s https://raw.githubusercontent.com/ros/rosdistro/master/ros.asc | sudo apt-key add -
sudo apt update
sudo apt install -y ros-melodic-desktop-full
echo "source /opt/ros/melodic/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

安装构建和图像桥接依赖：

```bash
sudo apt install -y \
  python3-pip \
  python3-venv \
  python3-catkin-tools \
  python3-rospy \
  ros-melodic-cv-bridge \
  ros-melodic-image-transport \
  ros-melodic-usb-cam
```

如果 `python3-rospy` 在当前源不可用，可以先使用系统 Python 2 的 ROS 节点外壳，或改用 C++ 节点。模板匹配核心本身只依赖 OpenCV 和 NumPy。

## 3. Python3 OpenCV 环境

Ubuntu 18.04 的系统 Python3 通常是 3.6。建议优先使用系统包或固定旧版 wheel：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-ubuntu18.txt
```

`requirements-ubuntu18.txt` 当前建议：

```text
numpy==1.19.5
opencv-python==4.5.5.64
```

如果机器人没有桌面显示环境，可以把 `opencv-python` 换成：

```bash
python -m pip uninstall -y opencv-python
python -m pip install opencv-python-headless==4.5.5.64
```

## 4. ROS 工作空间集成

创建工作空间：

```bash
mkdir -p ~/catkin_ws/src
cd ~/catkin_ws
catkin_make
source devel/setup.bash
```

把本项目放入一个 ROS package 中，例如：

```text
~/catkin_ws/src/save_level/
```

确保 package 中包含：

```text
scripts/ros_template_rescue_node.py
src/rescue_vision/
config/template_rescue_levels.json
templates/
```

给 ROS 脚本执行权限：

```bash
chmod +x scripts/ros_template_rescue_node.py
```

## 5. 准备模板图片

在 Ubuntu 端保持和 Windows 端相同的模板命名：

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

模板图片要尽量接近实际摄像头看到的目标。若机器人端识别的是打印纸，建议直接用机器人摄像头拍摄后裁剪模板。

## 6. 启动摄像头

USB 摄像头示例：

```bash
roslaunch usb_cam usb_cam-test.launch
```

确认图像话题：

```bash
rostopic list
rostopic hz /usb_cam/image_raw
```

如果相机话题不是 `/camera/image_raw`，启动识别节点时通过 `_image_topic` 指定。

## 7. 启动模板识别节点

示例：

```bash
rosrun save_level ros_template_rescue_node.py \
  _template_dir:=/home/ubuntu/catkin_ws/src/save_level/templates \
  _config:=/home/ubuntu/catkin_ws/src/save_level/config/template_rescue_levels.json \
  _image_topic:=/usb_cam/image_raw \
  _threshold:=0.72
```

查看识别结果：

```bash
rostopic echo /template_rescue_vision_node/result
```

查看调试图像：

```bash
rqt_image_view /template_rescue_vision_node/annotated
```

## 8. 阈值调试

建议从 `0.72` 开始：

- 清晰正对但识别不到：降到 `0.65` 到 `0.70`。
- 误识别较多：升到 `0.80` 到 `0.85`。
- 光照变化明显：可开启 `_edges:=true`。

示例：

```bash
rosrun save_level ros_template_rescue_node.py \
  _template_dir:=/home/ubuntu/catkin_ws/src/save_level/templates \
  _config:=/home/ubuntu/catkin_ws/src/save_level/config/template_rescue_levels.json \
  _image_topic:=/usb_cam/image_raw \
  _threshold:=0.68 \
  _edges:=true
```

## 9. 实机部署建议

- 固定摄像头位置和识别距离，减少尺度和角度变化。
- 尽量让标识出现在画面中央，减少背景干扰。
- 先在 Windows 摄像头调通，再把同一套模板复制到 Ubuntu 端。
- 机器人端如果误识别，优先用机器人摄像头重新采集模板，而不是马上训练 YOLO。

## 10. YOLO 备选路线

如果后续模板匹配无法满足需求，再考虑 YOLO：

```text
采集数据 -> 标注 9 类 -> 训练 YOLOv5/YOLOv8 -> 导出 best.onnx -> OpenCV DNN 推理
```

Ubuntu 18.04 上建议使用 YOLOv5 导出的 ONNX，导出参数优先保持：

```text
imgsz=640
opset=12
```

不要在机器人端直接安装大型训练依赖。训练环境和部署环境分开，部署端只保留 OpenCV、NumPy 和 ROS 相关依赖。
