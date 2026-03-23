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
                   R_target2cam_list, t_target2cam_list,
                   eye_to_hand=False):
    """Run all 5 OpenCV hand-eye calibration methods.

    Args:
        R_gripper2base_list: List of 3x3 rotation matrices (gripper-to-base).
        t_gripper2base_list: List of 3x1 translation vectors (gripper-to-base).
        R_target2cam_list: List of 3x3 rotation matrices (target-to-camera).
        t_target2cam_list: List of 3x1 translation vectors (target-to-camera).
        eye_to_hand: If True, solve for cam2base (camera fixed externally).

    Returns:
        Dict of {method_name: (R, t, error)}.
        For eye-in-hand: R, t = cam2gripper.
        For eye-to-hand: R, t = cam2base.
    """
    # Eye-to-hand: invert gripper2base -> base2gripper, then calibrateHandEye
    # gives cam2base instead of cam2gripper.
    if eye_to_hand:
        R_input = []
        t_input = []
        for R_g, t_g in zip(R_gripper2base_list, t_gripper2base_list):
            T = np.eye(4)
            T[:3, :3] = R_g
            T[:3, 3:4] = t_g
            T_inv = np.linalg.inv(T)
            R_input.append(T_inv[:3, :3])
            t_input.append(T_inv[:3, 3:4])
    else:
        R_input = R_gripper2base_list
        t_input = t_gripper2base_list

    results = {}

    for name, method in METHODS.items():
        try:
            R_result, t_result = cv2.calibrateHandEye(
                R_input,
                t_input,
                R_target2cam_list,
                t_target2cam_list,
                method=method,
            )

            error = compute_consistency_error(
                R_gripper2base_list, t_gripper2base_list,
                R_target2cam_list, t_target2cam_list,
                R_result, t_result,
                eye_to_hand=eye_to_hand,
            )

            results[name] = (R_result, t_result, error)
        except cv2.error as e:
            print(f"[WARN] Method {name} failed: {e}")
            results[name] = (None, None, float("inf"))

    return results


def compute_consistency_error(R_g2b_list, t_g2b_list,
                              R_t2c_list, t_t2c_list,
                              R_result, t_result,
                              eye_to_hand=False):
    """Compute the AX=XB consistency error for a given hand-eye result.

    Eye-in-hand (X = cam2gripper):
      A_i = gripper2base_i^{-1} * gripper2base_{i+1}
      B_i = target2cam_i * target2cam_{i+1}^{-1}
      Check: A_i * X ≈ X * B_i

    Eye-to-hand (X = cam2base):
      A_i = base2gripper_i^{-1} * base2gripper_{i+1}
      B_i = target2cam_i * target2cam_{i+1}^{-1}
      Check: A_i * X ≈ X * B_i

    Returns:
        Mean rotation error (degrees) + translation error (meters).
    """
    n = len(R_g2b_list)
    if n < 2:
        return float("inf")

    X = np.eye(4)
    X[:3, :3] = R_result
    X[:3, 3:4] = t_result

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

        if eye_to_hand:
            # For eye-to-hand: use base2gripper (inverted) for relative motion
            T_b2g_i = np.linalg.inv(T_g2b_i)
            T_b2g_j = np.linalg.inv(T_g2b_j)
            A = np.linalg.inv(T_b2g_i) @ T_b2g_j
        else:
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


def print_results(results, eye_to_hand=False):
    """Print all method results in a comparison table."""
    transform_label = "cam2base" if eye_to_hand else "cam2gripper"
    print("\n" + "=" * 70)
    print(f"Hand-Eye Calibration Results ({transform_label})")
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
