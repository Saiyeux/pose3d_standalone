# 3D Pose Estimation - Standalone Version

基于 RTMPose3D 的独立3D人体姿态估计工具，优化用于视频和摄像头实时处理。

## 特性

- 支持摄像头实时输入
- 支持视频文件处理
- 支持单张图像处理
- 实时 FPS 显示
- 帧跳过功能（提高处理速度）
- 输入缩放功能
- 暂停/继续控制
- 性能统计输出
- CPU 优化（适用于 AMD 9800X3D 等高性能CPU）

## 目录结构

```
pose3d_standalone/
├── demo/
│   ├── body3d_img2pose_demo.py       # 原始脚本
│   ├── body3d_video_optimized.py     # 优化版脚本（推荐）
│   └── rtmdet_m_640-8xb32_coco-person.py
├── configs/
│   └── rtmw3d-l_8xb64_cocktail14-384x288.py
├── rtmpose3d/                         # 自定义模块
│   ├── __init__.py
│   ├── pose_estimator.py
│   ├── rtmw3d_head.py
│   ├── simcc_3d_label.py
│   ├── loss.py
│   └── utils.py
├── weights/                           # 模型权重 (315MB)
│   ├── rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth
│   └── rtmw3d-l_cock14-0d4ad840_20240422.pth
├── output/                            # 输出目录
├── requirements.txt
├── install.sh
└── README.md
```

## 安装

### 方法1: 使用安装脚本（推荐）

```bash
cd pose3d_standalone
chmod +x install.sh
./install.sh
```

### 方法2: 手动安装

```bash
# 1. 安装 openmim
pip install -U openmim

# 2. 使用 mim 安装 MMPose 生态系统
mim install mmengine
mim install "mmcv>=2.0.0"
mim install "mmdet>=3.0.0"
mim install "mmpose>=1.0.0"

# 3. 安装其他依赖
pip install opencv-python numpy json-tricks
```

### 系统要求

- Python 3.8 - 3.10
- PyTorch 2.0+ (CPU 版本即可)
- 8GB+ RAM
- 推荐: AMD 9800X3D 或类似高性能 CPU

## 使用方法

### 1. 摄像头实时处理（优化版）

```bash
python demo/body3d_video_optimized.py \
  demo/rtmdet_m_640-8xb32_coco-person.py \
  weights/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth \
  configs/rtmw3d-l_8xb64_cocktail14-384x288.py \
  weights/rtmw3d-l_cock14-0d4ad840_20240422.pth \
  --input webcam \
  --show \
  --show-fps \
  --device cpu \
  --output-root output
```

### 2. 处理视频文件

```bash
python demo/body3d_video_optimized.py \
  demo/rtmdet_m_640-8xb32_coco-person.py \
  weights/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth \
  configs/rtmw3d-l_8xb64_cocktail14-384x288.py \
  weights/rtmw3d-l_cock14-0d4ad840_20240422.pth \
  --input /path/to/video.mp4 \
  --show \
  --show-fps \
  --device cpu \
  --output-root output
```

### 3. 性能优化选项

#### 跳帧处理（2倍速度）
```bash
--skip-frames 1  # 处理每隔一帧
```

#### 降低输入分辨率（更快）
```bash
--resize-factor 0.5  # 输入缩放到50%
```

#### 限制检测人数
```bash
--max-persons 1  # 只处理最显著的1个人
```

#### 综合优化示例
```bash
python demo/body3d_video_optimized.py \
  demo/rtmdet_m_640-8xb32_coco-person.py \
  weights/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth \
  configs/rtmw3d-l_8xb64_cocktail14-384x288.py \
  weights/rtmw3d-l_cock14-0d4ad840_20240422.pth \
  --input webcam \
  --show \
  --show-fps \
  --device cpu \
  --skip-frames 1 \
  --resize-factor 0.75 \
  --max-persons 1 \
  --output-root output
```

### 4. 处理单张图像（原始脚本）

```bash
python demo/body3d_img2pose_demo.py \
  demo/rtmdet_m_640-8xb32_coco-person.py \
  weights/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth \
  configs/rtmw3d-l_8xb64_cocktail14-384x288.py \
  weights/rtmw3d-l_cock14-0d4ad840_20240422.pth \
  --input image.png \
  --device cpu \
  --output-root output
```

## 键盘控制（实时模式）

- `ESC` - 退出程序
- `SPACE` - 暂停/继续

## 参数说明

### 基础参数
- `--input` - 输入源 (`webcam` / 视频路径 / 图像路径)
- `--show` - 显示可视化窗口
- `--device` - 设备 (`cpu` / `cuda:0`)
- `--output-root` - 输出目录

### 优化参数（仅优化版脚本）
- `--show-fps` - 显示FPS统计
- `--skip-frames N` - 每N+1帧处理一次
- `--resize-factor F` - 输入缩放因子 (0.5 = 50%)
- `--max-persons N` - 最大处理人数

### 检测参数
- `--bbox-thr` - 边界框置信度阈值 (默认: 0.5)
- `--kpt-thr` - 关键点置信度阈值 (默认: 0.3)

### 可视化参数
- `--thickness` - 骨架线条粗细 (默认: 1)
- `--radius` - 关键点半径 (默认: 3)
- `--num-instances` - 显示人数 (默认: 1)

### 高级参数
- `--save-predictions` - 保存预测结果为JSON
- `--disable-rebase-keypoint` - 禁用高度归零

## 性能建议

### AMD 9800X3D 优化建议
```bash
# 实时摄像头 (目标: 20+ FPS)
--skip-frames 0 --resize-factor 0.75 --max-persons 1

# 高质量视频处理
--skip-frames 0 --resize-factor 1.0

# 快速预览
--skip-frames 2 --resize-factor 0.5 --max-persons 1
```

## 故障排除

### 1. 摄像头无法打开
```bash
# 测试摄像头
python -c "import cv2; cap = cv2.VideoCapture(0); print('摄像头可用' if cap.isOpened() else '摄像头不可用')"
```

### 2. CUDA 不可用（预期行为）
由于 PyTorch 版本较低，50系显卡无法使用CUDA。使用 `--device cpu` 即可。

### 3. 内存不足
- 使用 `--resize-factor 0.5` 降低输入分辨率
- 使用 `--max-persons 1` 限制检测人数
- 增加 `--skip-frames` 值

### 4. FPS 太低
- 确保使用优化版脚本 `body3d_video_optimized.py`
- 添加 `--skip-frames 1` 或更高
- 降低 `--resize-factor` 到 0.5-0.75
- 使用 `--max-persons 1`

## 输出说明

### 视频输出
- 保存在 `output/` 目录
- 格式: MP4 (H.264)
- 包含2D检测框、3D姿态可视化

### JSON预测结果
使用 `--save-predictions` 生成，包含：
- 每帧的3D关键点坐标
- 关键点置信度
- 元数据信息

## 技术细节

### 处理流程
```
输入帧 → 人体检测(RTMDet) → 2D姿态估计 → 3D姿态估计(RTMW3D) → 可视化输出
```

### 坐标系统
- 原始输出: 相机坐标系
- 处理后: 负变换 + 轴重排 [-x, -z, -y]
- 高度归零: 最低关键点 z=0

### 模型信息
- **检测器**: RTMDet-M (95MB)
  - 输入: 640x640
  - 类别: Person
  - Backbone: CSPNeXt-M

- **姿态估计器**: RTMW3D-L (221MB)
  - 输入: 384x288
  - 输出: 3D关键点 (17点)
  - 数据集: Cocktail14

## 许可证

基于 MMPose 项目，遵循 Apache 2.0 许可证。

## 参考

- [MMPose](https://github.com/open-mmlab/mmpose)
- [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)
- [RTMPose3D](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose3d)

## 更新日志

### v1.0 (2025-10-24)
- 初始版本
- 支持视频/摄像头/图像输入
- 添加优化版脚本
- CPU 性能优化
- 实时 FPS 显示
- 帧跳过和输入缩放功能
