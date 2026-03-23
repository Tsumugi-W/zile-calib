"""Hand-eye calibration solver using OpenCV calibrateHandEye (AX=XB)."""

import cv2
import numpy as np

# All available OpenCV hand-eye calibration methods
METHODS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def solve_hand_eye(R_gripper2base_list, t_gripper2base_list,
                   R_target2cam_list, t_target2cam_list):
    """Run all 5 OpenCV hand-eye calibration methods.

    Args:
        R_gripper2base_list: List of 3x3 rotation matrices (gripper-to-base).
        t_gripper2base_list: List of 3x1 translation vectors (gripper-to-base).
        R_target2cam_list: List of 3x3 rotation matrices (target-to-camera).
        t_target2cam_list: List of 3x1 translation vectors (target-to-camera).

    Returns:
        Dict of {method_name: (R_cam2gripper, t_cam2gripper, error)}.
    """
    results = {}

    for name, method in METHODS.items():
        try:
            R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
                R_gripper2base_list,
                t_gripper2base_list,
                R_target2cam_list,
                t_target2cam_list,
                method=method,
            )

            error = compute_consistency_error(
                R_gripper2base_list, t_gripper2base_list,
                R_target2cam_list, t_target2cam_list,
                R_cam2gripper, t_cam2gripper,
            )

            results[name] = (R_cam2gripper, t_cam2gripper, error)
        except cv2.error as e:
            print(f"[WARN] Method {name} failed: {e}")
            results[name] = (None, None, float("inf"))

    return results


def compute_consistency_error(R_g2b_list, t_g2b_list,
                              R_t2c_list, t_t2c_list,
                              R_cam2gripper, t_cam2gripper):
    """Compute the AX=XB consistency error for a given hand-eye result.

    For each pair (i, j), compute:
      A = T_cam_j * T_cam_i^{-1}   (relative camera motion)
      B = T_gripper_j^{-1} * T_gripper_i  (wait -- for eye-in-hand:)

    Actually, for eye-in-hand AX=XB:
      A_i = gripper2base_i^{-1} * gripper2base_{i+1}  (relative gripper motion)
      B_i = target2cam_i * target2cam_{i+1}^{-1}      (relative target motion)
      X = cam2gripper

    We check: A_i * X ≈ X * B_i  for consecutive pairs.

    Returns:
        Mean rotation error (degrees) + translation error (meters).
    """
    n = len(R_g2b_list)
    if n < 2:
        return float("inf")

    X = np.eye(4)
    X[:3, :3] = R_cam2gripper
    X[:3, 3:4] = t_cam2gripper

    rot_errors = []
    trans_errors = []

    for i in range(n - 1):
        # Build 4x4 transforms
        T_g2b_i = np.eye(4)
        T_g2b_i[:3, :3] = R_g2b_list[i]
        T_g2b_i[:3, 3:4] = t_g2b_list[i]

        T_g2b_j = np.eye(4)
        T_g2b_j[:3, :3] = R_g2b_list[i + 1]
        T_g2b_j[:3, 3:4] = t_g2b_list[i + 1]

        T_t2c_i = np.eye(4)
        T_t2c_i[:3, :3] = R_t2c_list[i]
        T_t2c_i[:3, 3:4] = t_t2c_list[i]

        T_t2c_j = np.eye(4)
        T_t2c_j[:3, :3] = R_t2c_list[i + 1]
        T_t2c_j[:3, 3:4] = t_t2c_list[i + 1]

        # Relative motions
        A = np.linalg.inv(T_g2b_i) @ T_g2b_j
        B = T_t2c_i @ np.linalg.inv(T_t2c_j)

        # AX vs XB
        AX = A @ X
        XB = X @ B

        # Rotation error (angle between AX and XB rotations)
        R_diff = AX[:3, :3].T @ XB[:3, :3]
        angle = np.arccos(np.clip((np.trace(R_diff) - 1) / 2, -1, 1))
        rot_errors.append(np.degrees(angle))

        # Translation error
        t_diff = np.linalg.norm(AX[:3, 3] - XB[:3, 3])
        trans_errors.append(t_diff)

    mean_rot = np.mean(rot_errors)
    mean_trans = np.mean(trans_errors)

    return mean_rot + mean_trans * 100  # Combined metric (deg + cm)


def pick_best_result(results):
    """Pick the method with the lowest consistency error.

    Args:
        results: Dict from solve_hand_eye().

    Returns:
        (best_method_name, R_cam2gripper, t_cam2gripper, error).
    """
    best_name = None
    best_error = float("inf")

    for name, (R, t, error) in results.items():
        if R is not None and error < best_error:
            best_error = error
            best_name = name

    if best_name is None:
        return None, None, None, float("inf")

    R, t, error = results[best_name]
    return best_name, R, t, error


def print_results(results):
    """Print all method results in a comparison table."""
    print("\n" + "=" * 70)
    print("Hand-Eye Calibration Results (cam2gripper)")
    print("=" * 70)

    for name, (R, t, error) in results.items():
        if R is None:
            print(f"\n  [{name}] FAILED")
            continue

        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3:4] = t
        tx, ty, tz = t.ravel()

        print(f"\n  [{name}]  error={error:.4f}")
        print(f"    Translation: x={tx:.6f}  y={ty:.6f}  z={tz:.6f} (m)")
        print(f"    4x4 Matrix:")
        for row in T:
            print("      " + " ".join(f"{v:10.6f}" for v in row))

    best_name, R, t, error = pick_best_result(results)
    if best_name:
        print(f"\n  >>> Best method: {best_name} (error={error:.4f})")
    print("=" * 70)
