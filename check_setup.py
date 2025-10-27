#!/usr/bin/env python3
"""
Setup verification script for pose3d_standalone
"""
import sys
import os
from pathlib import Path

def check_file(filepath, description):
    """Check if a file exists."""
    if Path(filepath).exists():
        print(f"✓ {description}")
        return True
    else:
        print(f"✗ {description} - NOT FOUND: {filepath}")
        return False

def check_import(module_name, package_name=None):
    """Check if a Python module can be imported."""
    try:
        __import__(module_name)
        display_name = package_name if package_name else module_name
        print(f"✓ {display_name} installed")
        return True
    except ImportError:
        display_name = package_name if package_name else module_name
        print(f"✗ {display_name} NOT installed")
        return False

def main():
    print("="*70)
    print("  3D Pose Estimation - Setup Verification")
    print("="*70)
    print()

    all_ok = True

    # Check Python version
    print("Checking Python version...")
    py_version = sys.version_info
    if 3.8 <= py_version.major + py_version.minor/10 <= 3.10:
        print(f"✓ Python {py_version.major}.{py_version.minor}.{py_version.micro}")
    else:
        print(f"⚠ Python {py_version.major}.{py_version.minor}.{py_version.micro} (recommended: 3.8-3.10)")
    print()

    # Check required Python packages
    print("Checking Python packages...")
    packages = [
        ("torch", "PyTorch"),
        ("torchvision", "TorchVision"),
        ("cv2", "OpenCV"),
        ("numpy", "NumPy"),
        ("mmengine", "MMEngine"),
        ("mmcv", "MMCV"),
        ("mmdet", "MMDetection"),
        ("mmpose", "MMPose"),
        ("json_tricks", "json-tricks"),
    ]

    for module, name in packages:
        if not check_import(module, name):
            all_ok = False
    print()

    # Check project files
    print("Checking project files...")
    files = [
        ("demo/body3d_img2pose_demo.py", "Original demo script"),
        ("demo/body3d_video_optimized.py", "Optimized video script"),
        ("demo/rtmdet_m_640-8xb32_coco-person.py", "Detection config"),
        ("configs/rtmw3d-l_8xb64_cocktail14-384x288.py", "Pose3D config"),
        ("rtmpose3d/__init__.py", "RTMPose3D module"),
        ("weights/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth", "Detection weights"),
        ("weights/rtmw3d-l_cock14-0d4ad840_20240422.pth", "Pose3D weights"),
    ]

    for filepath, description in files:
        if not check_file(filepath, description):
            all_ok = False
    print()

    # Check webcam
    print("Checking webcam...")
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print("✓ Webcam accessible")
            cap.release()
        else:
            print("⚠ Webcam not accessible (optional)")
    except Exception as e:
        print(f"⚠ Could not check webcam: {e}")
    print()

    # Summary
    print("="*70)
    if all_ok:
        print("✓ All checks passed! You're ready to go.")
        print()
        print("Quick start:")
        print("  ./run_webcam.sh                    # Test with webcam")
        print("  ./run_video.sh your_video.mp4      # Process a video")
        print()
        print("See QUICKSTART.md for more examples.")
    else:
        print("✗ Some checks failed. Please install missing dependencies:")
        print("  ./install.sh")
        print()
        print("Or manually install with:")
        print("  pip install -r requirements.txt")
    print("="*70)

if __name__ == "__main__":
    main()
