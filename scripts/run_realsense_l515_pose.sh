#!/bin/bash
# RealSense L515实时3D姿态估计 - 启动脚本

echo "=========================================="
echo "  RealSense L515 3D Pose Estimation"
echo "=========================================="

# 1. 检查pyrealsense2安装
# echo "检查pyrealsense2..."
# python -c "import pyrealsense2 as rs; print(f'pyrealsense2版本: {rs.__version__}')" 2>/dev/null
# if [ $? -ne 0 ]; then
#     echo "错误: pyrealsense2未安装"
#     echo "请运行: pip install pyrealsense2"
#     exit 1
# fi

# 2. 检查RealSense设备（允许失败，因为可能正在初始化）
echo "检查RealSense设备..."
python -c "
import pyrealsense2 as rs
import sys

try:
    ctx = rs.context()
    devices = ctx.query_devices()

    if len(devices) == 0:
        print('警告: 当前未检测到设备，但程序会自动重试')
        sys.exit(0)  # 不阻止启动

    dev = devices[0]
    print(f'检测到设备: {dev.get_info(rs.camera_info.name)}')
    print(f'序列号: {dev.get_info(rs.camera_info.serial_number)}')

except Exception as e:
    print(f'设备检测出错: {e}')
    print('程序会尝试自动重连')
    sys.exit(0)  # 不阻止启动
" 2>&1

# 3. 检查USB权限（Linux）
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    echo "检查USB权限..."
    if ! groups | grep -q 'plugdev\|dialout'; then
        echo "警告: 当前用户可能没有USB访问权限"
        echo "如果遇到权限问题，请运行："
        echo "  sudo usermod -a -G plugdev $USER"
        echo "  然后注销重新登录"
    fi
fi

# 4. 设置环境变量（优化性能）
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

# 5. 启动程序
echo ""
echo "启动姿态估计程序..."
echo "如果5秒内无响应，程序会自动重试，请耐心等待"
echo ""

python demo/body3d_realsense_l515_demo.py \
  demo/rtmdet_m_640-8xb32_coco-person.py \
  weights/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth \
  configs/rtmw3d-l_8xb64_cocktail14-384x288.py \
  weights/rtmw3d-l_cock14-0d4ad840_20240422.pth \
  --device cpu \
  --output-root output/realsense_l515 \
  --show-fps \
  --max-persons 1 \
  "$@"

EXIT_CODE=$?

echo ""
echo "=========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "程序正常退出"
else
    echo "程序异常退出 (代码: $EXIT_CODE)"
fi
echo "=========================================="

exit $EXIT_CODE
