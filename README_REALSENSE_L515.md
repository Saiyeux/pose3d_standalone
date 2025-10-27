# RealSense L515 实时3D人体姿态估计

基于Intel RealSense L515和RTMPose3D的实时3D人体姿态估计系统，在RGB视频上叠加骨架和关键点深度值。

## 特性

- ✅ RealSense L515 RGB-D数据采集
- ✅ 实时3D人体姿态估计
- ✅ 关键点深度值实时标注
- ✅ 健壮的超时处理（永不因超时退出）
- ✅ 性能监控和优化
- ✅ 用户交互控制

## 快速开始

### 1. 安装依赖

```bash
# 安装RealSense SDK和其他依赖
pip install -r requirements_realsense.txt

# 如果上面失败，使用mim安装MMPose生态系统
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"
mim install "mmdet>=3.0.0"
mim install "mmpose>=1.0.0"

# 安装RealSense
pip install pyrealsense2
```

### 2. 连接L515相机

- 使用USB 3.0端口（推荐主板后置端口）
- 确保L515固件最新
- Linux用户需要配置USB权限：
  ```bash
  sudo usermod -a -G plugdev $USER
  # 注销重新登录
  ```

### 3. 运行程序

```bash
# 基础运行
./scripts/run_realsense_l515_pose.sh

# 性能优化模式（推荐）
./scripts/run_realsense_l515_pose.sh --skip-frames 1 --resize-factor 0.75

# 高质量录制模式
./scripts/run_realsense_l515_pose.sh --save-video --skip-frames 0
```

## 命令行参数

### 基础参数

```bash
python demo/body3d_realsense_l515_demo.py \
  <det_config> \
  <det_checkpoint> \
  <pose3d_config> \
  <pose3d_checkpoint> \
  [选项]
```

### 常用选项

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--device` | cpu | 推理设备 (cpu/cuda:0) |
| `--bbox-thr` | 0.5 | 检测框置信度阈值 |
| `--kpt-thr` | 0.3 | 关键点置信度阈值 |
| `--skip-frames` | 0 | 跳帧数 (0=全部, 1=每2帧处理1帧) |
| `--resize-factor` | 1.0 | 输入图像缩放因子 |
| `--max-persons` | 1 | 最大处理人数 |
| `--show-fps` | False | 显示FPS信息 |
| `--save-video` | False | 保存视频 |
| `--output-root` | output/realsense_l515 | 输出目录 |

### L515专用参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--rgb-resolution` | 1280x720 | RGB分辨率 |
| `--depth-resolution` | 1024x768 | 深度分辨率 |
| `--fps` | 30 | 帧率 |
| `--laser-power` | 100 | 激光功率 (0-100%) |

## 键盘控制

| 按键 | 功能 |
|------|------|
| ESC | 退出程序 |
| SPACE | 暂停/继续 |
| K | 切换关键点显示模式 (17点/133点) |
| S | 打印详细统计信息 |

## 性能优化

### 目标性能

- **FPS**: ≥15 FPS (AMD 9800X3D CPU)
- **延迟**: <100ms
- **有效帧率**: >90%

### 优化组合

```bash
# 流畅模式（推荐）
./scripts/run_realsense_l515_pose.sh \
  --skip-frames 1 \
  --resize-factor 0.75 \
  --max-persons 1

# 高质量模式
./scripts/run_realsense_l515_pose.sh \
  --skip-frames 0 \
  --resize-factor 1.0

# 超快模式
./scripts/run_realsense_l515_pose.sh \
  --skip-frames 2 \
  --resize-factor 0.5 \
  --max-persons 1
```

## 故障排除

### Q1: "No device connected"

**原因**: USB连接问题或设备未被识别

**解决方案**:
```bash
# 1. 检查设备连接
lsusb | grep Intel  # Linux

# 2. 尝试不同USB端口（优先后置USB 3.0）

# 3. 检查USB权限（Linux）
sudo usermod -a -G plugdev $USER
# 注销重新登录

# 4. 重新插拔设备，等待10秒后再启动
```

### Q2: "Frame didn't arrive within timeout"

**现象**: 程序运行中频繁超时

**解决方案**:
```bash
# 本程序已内置自动重试，不会因超时退出

# 如果频繁超时（>50%），尝试：
# 1. 降低分辨率
--rgb-resolution 640x480

# 2. 减少帧率
--fps 15

# 3. 使用更短USB线缆（<1米）

# 4. 更新L515固件
# 访问 Intel RealSense官网下载固件更新工具
```

### Q3: 连续失败警告

**现象**: 控制台显示"连续失败30次"

**解决方案**:
```bash
# 1. 更换USB线缆（使用官方线缆或高质量USB 3.0线）

# 2. 更换USB端口（避免前置端口和集线器）

# 3. 降低激光功率（减少发热）
--laser-power 80

# 4. 测试L515硬件
realsense-viewer  # 如果此工具也失败，可能是硬件问题
```

### Q4: 深度值显示为空

**原因**: 人物距离超出有效范围或反光表面

**解决方案**:
```bash
# 1. 调整人物距离
# L515最佳距离：0.5m - 3m

# 2. 避免反光衣物
# 更换深色、无光泽衣物

# 3. 检查深度图
# 如果深度图中该区域是纯黑，说明传感器无法测量
```

### Q5: FPS太低

**解决方案**:
```bash
# 1. 启用性能优化
./scripts/run_realsense_l515_pose.sh \
  --skip-frames 1 \
  --resize-factor 0.75 \
  --max-persons 1

# 2. 关闭不必要的后台程序

# 3. 检查CPU占用
top  # 或 htop
```

## 输出说明

### 视频输出

```
output/realsense_l515/
└── l515_pose_<timestamp>.mp4
```

视频内容：
- RGB原视频
- 彩色人体骨架（根据深度渐变着色）
- 关键点深度值标注
- FPS和状态信息

### 深度值显示

- 位置：关键点右上方偏移10px
- 格式：
  - < 1m: 显示厘米（如 "85cm"）
  - ≥ 1m: 显示米（如 "1.25m"）
- 颜色：白色文字 + 半透明黑底
- 刷新：每帧实时更新

## 技术架构

```
RealSense L515
      ↓
[数据采集] → RGB帧 + 深度帧
      ↓
[人体检测] → RTMDet-M
      ↓
[3D姿态估计] → RTMW3D-L
      ↓
[深度查询] → 关键点深度值
      ↓
[可视化] → RGB + 骨架 + 深度标注
      ↓
显示/录制
```

## 目录结构

```
pose3d_standalone/
├── demo/
│   └── body3d_realsense_l515_demo.py  # 主程序
├── realsense_utils/                    # L515工具模块
│   ├── l515_capture.py                # 数据采集
│   ├── depth_query.py                 # 深度查询
│   └── single_view_visualizer.py      # 可视化
├── scripts/
│   └── run_realsense_l515_pose.sh     # 启动脚本
├── output/
│   └── realsense_l515/                # 输出目录
├── requirements_realsense.txt         # 依赖清单
├── DESIGN_REALSENSE_L515.md          # 设计文档
└── README_REALSENSE_L515.md          # 本文件
```

## 进阶使用

### 调整可视化

```python
# 修改 realsense_utils/single_view_visualizer.py
skeleton_thickness=3  # 加粗骨架线条
keypoint_radius=6     # 增大关键点圆圈
```

### 自定义深度范围

```python
# 修改 realsense_utils/depth_query.py
depth_valid_range=(0.5, 5.0)  # 限制深度范围为0.5-5米
```

### 切换深度平滑算法

```python
# 修改 realsense_utils/depth_query.py 的 __init__
use_median=False  # 使用均值而非中值
neighborhood_size=7  # 增大邻域到7x7
```

## 参考资料

- [Intel RealSense L515 文档](https://www.intelrealsense.com/lidar-camera-l515/)
- [pyrealsense2 API](https://intelrealsense.github.io/librealsense/python_docs/)
- [MMPose 文档](https://mmpose.readthedocs.io/)
- [设计文档](DESIGN_REALSENSE_L515.md)

## 许可证

基于 OpenMMLab MMPose 项目，遵循 Apache 2.0 许可证。

## 更新日志

### v1.0 (2025-10-27)
- ✅ 初始版本
- ✅ L515数据采集模块
- ✅ 实时深度查询
- ✅ 单视图可视化
- ✅ 健壮的超时处理
- ✅ 性能优化选项

---

**创建日期**: 2025-10-27
**作者**: Claude Code
