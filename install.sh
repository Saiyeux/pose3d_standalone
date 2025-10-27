#!/bin/bash
# Quick installation script for 3D Pose Estimation

set -e

echo "======================================"
echo "  3D Pose Estimation Setup"
echo "======================================"
echo ""

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Install openmim first
echo ""
echo "Installing openmim..."
pip install -U openmim

# Install MMPose ecosystem
echo ""
echo "Installing MMPose ecosystem..."
mim install mmengine
mim install "mmcv>=2.0.0"
mim install "mmdet>=3.0.0"
mim install "mmpose>=1.0.0"

# Install other requirements
echo ""
echo "Installing other dependencies..."
pip install opencv-python numpy json-tricks

echo ""
echo "======================================"
echo "  Installation Complete!"
echo "======================================"
echo ""
echo "Next steps:"
echo "  1. Download model weights (if not already present)"
echo "  2. Run: python demo/body3d_video_optimized.py --help"
echo ""
