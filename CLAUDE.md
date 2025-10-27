# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a standalone 3D human pose estimation system based on MMPose RTMPose3D, optimized for CPU-only execution (specifically AMD 9800X3D). The project extracts monocular 3D pose from video/webcam input using a two-stage pipeline: person detection (RTMDet) followed by 3D pose estimation (RTMW3D-L).

**Key characteristics:**
- Chinese documentation (README.md is primary reference)
- CPU-optimized for real-time processing
- Performance-focused with frame skipping and scaling options
- Based on MMPose ecosystem (mmengine, mmcv, mmdet, mmpose)

## Common Commands

### Running the System

```bash
# Webcam with default settings
./run_webcam.sh

# Webcam with performance optimizations
./run_webcam.sh --skip-frames 1 --resize-factor 0.75 --max-persons 1

# Process video file
./run_video.sh /path/to/video.mp4

# Single image processing (uses original script, not optimized version)
python demo/body3d_img2pose_demo.py \
  demo/rtmdet_m_640-8xb32_coco-person.py \
  weights/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth \
  configs/rtmw3d-l_8xb64_cocktail14-384x288.py \
  weights/rtmw3d-l_cock14-0d4ad840_20240422.pth \
  --input image.jpg \
  --device cpu \
  --output-root output
```

### Installation & Setup

```bash
# Automated installation (recommended)
./install.sh

# Verify environment
python check_setup.py

# Manual installation using mim (preferred method for MMPose ecosystem)
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"
mim install "mmdet>=3.0.0"
mim install "mmpose>=1.0.0"
pip install opencv-python numpy json-tricks
```

### Testing

There are no unit tests in this codebase. Validation is done via:
- `check_setup.py` - verifies all dependencies are installed
- Manual testing with webcam/video inputs

## Architecture

### Processing Pipeline

```
Input Frame
  ↓
[Preprocessing] - Optional resize (--resize-factor) and frame skip (--skip-frames)
  ↓
[Person Detection] - RTMDet-M (640x640 input, outputs bboxes)
  │ Config: demo/rtmdet_m_640-8xb32_coco-person.py
  │ Weight: weights/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth (95MB)
  ↓
[2D Pose Estimation] - Intermediate step (implicit in RTMW3D pipeline)
  ↓
[3D Pose Estimation] - RTMW3D-L (384x288 input, outputs 3D keypoints)
  │ Config: configs/rtmw3d-l_8xb64_cocktail14-384x288.py
  │ Weight: weights/rtmw3d-l_cock14-0d4ad840_20240422.pth (221MB)
  ↓
[Post-processing] - Coordinate transform: camera → [-x, -z, -y], optional rebase to ground
  ↓
[Visualization] - 2D bbox + 3D skeleton rendering
  ↓
Output Video/Display
```

### Custom Module Architecture (`rtmpose3d/`)

The `rtmpose3d/` directory contains custom implementations that extend MMPose:

1. **pose_estimator.py** (`TopdownPoseEstimator3D`)
   - Extends MMPose's `TopdownPoseEstimator` for 3D output
   - Adds default camera parameters (focal length, camera center)
   - Handles coordinate system transforms for 3D predictions

2. **rtmw3d_head.py** (`RTMW3DHead`)
   - Neural network head that predicts 3D keypoints
   - Uses SimCC (Simple Coordinate Classification) encoding for 3D
   - Registered in MMPose's model registry via `@MODELS.register_module()`

3. **simcc_3d_label.py** (`SimCC3DLabel`)
   - Codec for encoding/decoding 3D keypoint representations
   - Converts between raw coordinates and model-friendly format
   - Registered as `@CODECS.register_module()`

4. **loss.py** (`KLDiscretLoss3D`)
   - Custom loss function for 3D pose training
   - KL divergence-based loss for discrete coordinate predictions
   - Registered as `@MODELS.register_module()`

5. **utils.py**
   - Helper functions for 3D operations

**Module Loading**: The custom modules are loaded via:
- Config file: `custom_imports = dict(imports=['rtmpose3d'], allow_failed_imports=False)`
- Demo script: `from rtmpose3d import *  # noqa: F401, F403`

### Key Scripts

- **demo/body3d_video_optimized.py** - RECOMMENDED script for video/webcam
  - Adds FPS counter, frame skipping, resize, max persons limit
  - Performance monitoring and statistics
  - Pause/resume with SPACE key

- **demo/body3d_img2pose_demo.py** - Original script for single images
  - Basic functionality without optimizations
  - Use for static image processing only

### Coordinate Systems

The project uses multiple coordinate systems:
1. **Camera space** (raw model output): Standard camera coordinates
2. **Transformed space** (visualization): `[-x, -z, -y]` - negative transform + axis reordering
3. **Grounded space** (optional): Lowest keypoint height set to z=0 for ground plane alignment
   - Controlled by `--disable-rebase-keypoint` flag

### Configuration System

Uses MMPose config inheritance:
- Base config: `mmpose::_base_/default_runtime.py`
- Custom config: `configs/rtmw3d-l_8xb64_cocktail14-384x288.py`
- Detection config: `demo/rtmdet_m_640-8xb32_coco-person.py`

Configs specify:
- Model architecture (backbone: CSPNeXt, head: RTMW3D)
- Training parameters (epochs, learning rate, optimizer)
- Codec type (SimCC3DLabel for 3D keypoints)
- Dataset metadata (num_keypoints=133 for whole-body)

## Performance Tuning

Target FPS on AMD 9800X3D CPU:
- Default: 8-12 FPS (full quality)
- `--skip-frames 1`: 15-20 FPS (process every other frame)
- `--resize-factor 0.75`: 12-18 FPS (reduce input size to 75%)
- Combined optimization: 30+ FPS

Critical parameters for performance:
- `--skip-frames N` - Process every N+1 frames (0=all, 1=half, 2=third)
- `--resize-factor F` - Scale input (0.5=half res, 0.75=75%, 1.0=full)
- `--max-persons N` - Limit detections (1=fastest, -1=all people)
- `--device cpu` - Always use CPU (GPU not supported due to PyTorch version)

## Development Notes

### Adding New Features

1. **Modifying the pipeline**: Edit `demo/body3d_video_optimized.py`
   - Main loop starts around line 300+
   - Detection call: `inference_detector(detector, frame)`
   - Pose estimation: `inference_topdown(pose_estimator, frame, bboxes)`
   - Visualization: Uses MMPose's `Pose3dLocalVisualizer`

2. **Custom model components**: Add to `rtmpose3d/` directory
   - Must register with MMPose decorators (`@MODELS.register_module()`, etc.)
   - Import in `rtmpose3d/__init__.py`
   - Reference in config files

3. **Config changes**: Modify `configs/rtmw3d-l_8xb64_cocktail14-384x288.py`
   - Follows MMEngine config format
   - Can override base configs using `_base_` key

### Dependency Management

- **ALWAYS use `mim install` for MMPose ecosystem packages** (mmengine, mmcv, mmdet, mmpose)
- Regular pip for other packages (opencv-python, numpy, json-tricks)
- Version constraints:
  - Python: 3.8-3.10 (3.8.20 tested)
  - PyTorch: 2.0-2.4 (2.4.1 tested, CPU only)
  - MMPose: 1.0+ (1.3.2 tested)

### Model Weights

Weights are NOT in git, must be downloaded separately:
- RTMDet-M: `weights/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth`
- RTMW3D-L: `weights/rtmw3d-l_cock14-0d4ad840_20240422.pth`
- Total size: 315MB

Check existence before running demos.

### Webcam Device ID

Default webcam is device 0. If webcam fails:
- Check `/dev/video*` devices
- Modify `body3d_video_optimized.py:349` - change `cv2.VideoCapture(0)` to `1`, `2`, etc.

### Output Structure

```
output/
├── webcam.mp4              # Rendered webcam output
├── {video_name}.mp4        # Processed video files
└── results_*.json          # 3D keypoint predictions (if --save-predictions)
```

JSON output format (when `--save-predictions` enabled):
```json
{
  "frame_id": [...],
  "keypoints_3d": [...],  // Shape: [num_frames, num_persons, num_keypoints, 3]
  "keypoint_scores": [...] // Confidence values
}
```

## Troubleshooting

### Common Issues

1. **ModuleNotFoundError for mmpose/mmdet/mmcv**
   - Solution: Use `mim install` not pip install
   - Re-run: `pip install -U openmim && mim install mmengine mmcv mmdet mmpose`

2. **Webcam not opening**
   - Check device: `ls -l /dev/video*`
   - Test: `python -c "import cv2; cap = cv2.VideoCapture(0); print('OK' if cap.isOpened() else 'FAIL')"`
   - Try different device IDs in code

3. **Low FPS**
   - ALWAYS use `body3d_video_optimized.py` not `body3d_img2pose_demo.py`
   - Add: `--skip-frames 1 --resize-factor 0.75 --max-persons 1`

4. **CUDA unavailable** (expected)
   - RTX 50-series requires newer PyTorch than this project uses
   - CPU-only is intentional design, use `--device cpu`

5. **Import errors from `rtmpose3d` module**
   - Check config has: `custom_imports = dict(imports=['rtmpose3d'], allow_failed_imports=False)`
   - Verify all files in `rtmpose3d/` are present
   - Check `rtmpose3d/__init__.py` imports all modules

## References

- MMPose docs: https://mmpose.readthedocs.io/
- RTMPose3D project: https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose3d
- Model architecture: RTMW3D-L (whole-body 3D, 133 keypoints, Cocktail14 dataset)
