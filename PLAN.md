# Hand-Eye Calibration Script - Implementation Plan

## Overview

Eye-in-Hand calibration script (camera mounted on robot end-effector), using ChArUco board, with manual 4x4 matrix pose input via interactive CLI. Solver uses OpenCV `calibrateHandEye()`.

## Project Structure

```
calib/
├── hand_eye_calib.py          # Main entry point + CLI interactive loop
├── config.py                  # ChArUco board & calibration parameters
├── charuco_detector.py        # ChArUco detection + camera intrinsic calibration
├── image_source.py            # Live camera capture + file loading
├── pose_input.py              # 4x4 matrix CLI input + parsing/validation
├── solver.py                  # AX=XB hand-eye calibration (5 OpenCV methods)
├── result_io.py               # Save/load results, report generation
└── output/                    # Default output directory
    ├── intrinsics.yaml
    ├── hand_eye_result.yaml
    └── samples/               # Saved images and poses per sample
```

## Pipeline

```
[Generate ChArUco board PNG for printing]
        |
[Camera intrinsic calibration (if not already done)]
        |
[Interactive data collection loop] ──────────────────┐
  │  1. Move robot to new pose                       │
  │  2. Capture image (live) or load image (file)    │
  │  3. Detect ChArUco → solvePnP → target2cam      │
  │  4. Input 4x4 matrix → gripper2base              │
  │  5. Store (R_g2b, t_g2b, R_t2c, t_t2c)          │
  │  6. Repeat (min 10~15 samples recommended)       │
  └──────────────────────────────────────────────────┘
        |
[Run cv2.calibrateHandEye() with 5 methods]
        |
[Compare results, pick best by reprojection error]
        |
[Output cam2gripper 4x4 transform + report]
```

## Coordinate Frames (Eye-in-Hand)

```
AX = XB  where:
  A = cam_i_to_cam_j  (derived from target2cam pairs)
  B = gripper_i_to_gripper_j  (derived from gripper2base pairs)
  X = cam2gripper  (the unknown we solve for)

Input to cv2.calibrateHandEye():
  R_gripper2base, t_gripper2base  ← from user-input 4x4 matrices
  R_target2cam, t_target2cam      ← from solvePnP on ChArUco detections

Output:
  R_cam2gripper, t_cam2gripper    ← the hand-eye transform
```

## Dependencies

- Python 3.8+
- opencv-python (>= 4.7, includes aruco module)
- opencv-contrib-python (for charuco)
- numpy
- PyYAML
- scipy (for rotation utilities)

## Task Dependency Graph

```
#1 Config
 ├── #2 ChArUco detection + intrinsics
 ├── #3 Image capture module
 └── #4 Pose input/parsing
       └──── #5 Interactive data collection loop
                └── #6 Hand-eye solver (AX=XB)
                      └── #7 Result output + validation
```
