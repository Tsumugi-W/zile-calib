"""Hand-eye calibration configuration parameters."""

import os
import cv2

# ============================================================
# ChArUco Board Parameters
# ============================================================
CHARUCO_SQUARES_X = 5           # Number of squares in X direction
CHARUCO_SQUARES_Y = 7           # Number of squares in Y direction
CHARUCO_SQUARE_LENGTH = 0.04    # Square side length in meters
CHARUCO_MARKER_LENGTH = 0.03    # ArUco marker side length in meters
CHARUCO_DICT_TYPE = cv2.aruco.DICT_4X4_50  # ArUco dictionary type

# ============================================================
# Camera Parameters
# ============================================================
CAMERA_INDEX = 0                # Camera device index for live capture
CAMERA_WIDTH = 1280             # Capture resolution width
CAMERA_HEIGHT = 720             # Capture resolution height

# ============================================================
# Calibration Parameters
# ============================================================
MIN_SAMPLES = 3                 # Minimum samples to allow calibration
RECOMMENDED_SAMPLES = 15        # Recommended number of samples

# ============================================================
# Output Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
SAMPLES_DIR = os.path.join(OUTPUT_DIR, "samples")
INTRINSICS_PATH = os.path.join(OUTPUT_DIR, "intrinsics.yaml")
HAND_EYE_RESULT_PATH = os.path.join(OUTPUT_DIR, "hand_eye_result.yaml")
CHARUCO_BOARD_IMAGE_PATH = os.path.join(OUTPUT_DIR, "charuco_board.png")

os.makedirs(SAMPLES_DIR, exist_ok=True)


def get_charuco_board():
    """Create and return the ChArUco board object."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(CHARUCO_DICT_TYPE)
    # OpenCV >= 4.7 uses CharucoBoard(...), older versions use CharucoBoard_create(...)
    if hasattr(cv2.aruco, "CharucoBoard_create"):
        board = cv2.aruco.CharucoBoard_create(
            CHARUCO_SQUARES_X, CHARUCO_SQUARES_Y,
            CHARUCO_SQUARE_LENGTH, CHARUCO_MARKER_LENGTH,
            aruco_dict,
        )
    else:
        board = cv2.aruco.CharucoBoard(
            (CHARUCO_SQUARES_X, CHARUCO_SQUARES_Y),
            CHARUCO_SQUARE_LENGTH,
            CHARUCO_MARKER_LENGTH,
            aruco_dict,
        )
    return board, aruco_dict
