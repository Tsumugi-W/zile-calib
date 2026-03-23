"""ChArUco board detection and camera intrinsic calibration."""

import cv2
import numpy as np
import yaml

from config import (
    get_charuco_board,
    CHARUCO_BOARD_IMAGE_PATH,
    INTRINSICS_PATH,
    CHARUCO_SQUARES_X,
    CHARUCO_SQUARES_Y,
)


def generate_board_image(width=1200, height=1680):
    """Generate and save a printable ChArUco board image.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        The generated board image (numpy array).
    """
    board, _ = get_charuco_board()
    # OpenCV >= 4.7 uses generateImage(), older versions use draw()
    if hasattr(board, "generateImage"):
        img = board.generateImage((width, height), marginSize=40, borderBits=1)
    else:
        img = board.draw((width, height), marginSize=40, borderBits=1)
    cv2.imwrite(CHARUCO_BOARD_IMAGE_PATH, img)
    print(f"[INFO] ChArUco board saved to: {CHARUCO_BOARD_IMAGE_PATH}")
    return img


def detect_charuco(image, board=None, aruco_dict=None):
    """Detect ChArUco corners in an image.

    Args:
        image: Input BGR image.
        board: ChArUco board object (auto-created if None).
        aruco_dict: ArUco dictionary (auto-created if None).

    Returns:
        (charuco_corners, charuco_ids) or (None, None) if detection fails.
    """
    if board is None or aruco_dict is None:
        board, aruco_dict = get_charuco_board()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

    # OpenCV >= 4.7 uses ArucoDetector class, older versions use module-level function
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector_params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, detector_params)
        marker_corners, marker_ids, _ = detector.detectMarkers(gray)
    else:
        detector_params = cv2.aruco.DetectorParameters_create()
        marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(
            gray, aruco_dict, parameters=detector_params
        )

    if marker_ids is None or len(marker_ids) < 4:
        print("[WARN] Not enough ArUco markers detected.")
        return None, None

    charuco_retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
        marker_corners, marker_ids, gray, board
    )

    if charuco_retval < 4:
        print(f"[WARN] Only {charuco_retval} ChArUco corners found (need >= 4).")
        return None, None

    return charuco_corners, charuco_ids


def draw_charuco_detection(image, charuco_corners, charuco_ids):
    """Draw detected ChArUco corners on an image for visualization.

    Returns:
        Annotated image copy.
    """
    vis = image.copy()
    if charuco_corners is not None and charuco_ids is not None:
        cv2.aruco.drawDetectedCornersCharuco(vis, charuco_corners, charuco_ids, (0, 255, 0))
    return vis


def calibrate_camera_intrinsics(images):
    """Calibrate camera intrinsics from a list of images with ChArUco boards.

    Args:
        images: List of BGR images.

    Returns:
        (camera_matrix, dist_coeffs, reprojection_error) or (None, None, None).
    """
    board, aruco_dict = get_charuco_board()

    all_corners = []
    all_ids = []
    image_size = None

    for i, img in enumerate(images):
        if image_size is None:
            image_size = (img.shape[1], img.shape[0])

        corners, ids = detect_charuco(img, board, aruco_dict)
        if corners is not None:
            all_corners.append(corners)
            all_ids.append(ids)
            print(f"  Image {i + 1}: {len(ids)} corners detected")
        else:
            print(f"  Image {i + 1}: detection failed, skipped")

    if len(all_corners) < 3:
        print("[ERROR] Need at least 3 valid images for intrinsic calibration.")
        return None, None, None

    retval, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
        all_corners, all_ids, board, image_size, None, None
    )

    print(f"\n[INFO] Intrinsic calibration done. Reprojection error: {retval:.4f} px")
    print(f"  Camera matrix:\n{camera_matrix}")
    print(f"  Distortion coefficients: {dist_coeffs.ravel()}")

    return camera_matrix, dist_coeffs, retval


def save_intrinsics(camera_matrix, dist_coeffs, path=None):
    """Save camera intrinsics to YAML file."""
    path = path or INTRINSICS_PATH
    data = {
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.tolist(),
    }
    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=False)
    print(f"[INFO] Intrinsics saved to: {path}")


def load_intrinsics(path=None):
    """Load camera intrinsics from YAML file.

    Returns:
        (camera_matrix, dist_coeffs) or (None, None) if file not found.
    """
    path = path or INTRINSICS_PATH
    try:
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        camera_matrix = np.array(data["camera_matrix"], dtype=np.float64)
        dist_coeffs = np.array(data["dist_coeffs"], dtype=np.float64)
        print(f"[INFO] Intrinsics loaded from: {path}")
        return camera_matrix, dist_coeffs
    except FileNotFoundError:
        print(f"[WARN] Intrinsics file not found: {path}")
        return None, None


def estimate_board_pose(image, camera_matrix, dist_coeffs):
    """Estimate the ChArUco board pose relative to the camera.

    Args:
        image: BGR image.
        camera_matrix: 3x3 camera intrinsic matrix.
        dist_coeffs: Distortion coefficients.

    Returns:
        (rvec, tvec) rotation and translation vectors, or (None, None).
        rvec/tvec represent target-to-camera transform.
    """
    board, aruco_dict = get_charuco_board()
    corners, ids = detect_charuco(image, board, aruco_dict)

    if corners is None:
        return None, None

    success, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(
        corners, ids, board, camera_matrix, dist_coeffs, None, None
    )

    if not success:
        print("[WARN] Board pose estimation failed.")
        return None, None

    return rvec, tvec
