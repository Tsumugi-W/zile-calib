"""Result output, save/load, and report generation."""

import os
import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from config import HAND_EYE_RESULT_PATH, OUTPUT_DIR


def matrix_to_pose_string(T):
    """Convert 4x4 matrix to readable string with xyz + quaternion."""
    t = T[:3, 3]
    R = T[:3, :3]
    quat = Rotation.from_matrix(R).as_quat()  # [qx, qy, qz, qw]
    rpy = Rotation.from_matrix(R).as_euler("xyz", degrees=True)

    lines = [
        f"  Translation : x={t[0]:.6f}  y={t[1]:.6f}  z={t[2]:.6f} (m)",
        f"  Quaternion  : qx={quat[0]:.6f}  qy={quat[1]:.6f}  qz={quat[2]:.6f}  qw={quat[3]:.6f}",
        f"  Euler (deg) : roll={rpy[0]:.4f}  pitch={rpy[1]:.4f}  yaw={rpy[2]:.4f}",
    ]
    return "\n".join(lines)


def save_hand_eye_result(R_result, t_result, method_name, error,
                         all_results=None, path=None, eye_to_hand=False):
    """Save hand-eye calibration result to YAML and numpy files.

    Args:
        R_result: 3x3 rotation matrix.
        t_result: 3x1 translation vector.
        method_name: Name of the method used.
        error: Consistency error metric.
        all_results: Optional dict of all method results.
        path: Output YAML path.
        eye_to_hand: If True, result is cam2base; otherwise cam2gripper.
    """
    path = path or HAND_EYE_RESULT_PATH

    T = np.eye(4)
    T[:3, :3] = R_result
    T[:3, 3:4] = t_result

    quat = Rotation.from_matrix(R_result).as_quat().tolist()

    prefix = "cam2base" if eye_to_hand else "cam2gripper"
    calib_type = "eye-to-hand" if eye_to_hand else "eye-in-hand"

    data = {
        "calibration_type": calib_type,
        "method": method_name,
        "error": float(error),
        f"{prefix}_matrix": T.tolist(),
        f"{prefix}_translation": t_result.ravel().tolist(),
        f"{prefix}_quaternion_xyzw": quat,
    }

    if all_results:
        comparison = {}
        for name, (R, t, err) in all_results.items():
            if R is not None:
                comparison[name] = {
                    "error": float(err),
                    "translation": t.ravel().tolist(),
                }
        data["all_methods"] = comparison

    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=False)

    # Also save as numpy
    npy_path = os.path.splitext(path)[0] + ".npy"
    np.save(npy_path, T)

    print(f"[INFO] Result saved to: {path}")
    print(f"[INFO] Numpy matrix saved to: {npy_path}")


def load_hand_eye_result(path=None):
    """Load hand-eye result from YAML.

    Returns:
        Dict with result data, or None.
    """
    path = path or HAND_EYE_RESULT_PATH
    try:
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        print(f"[INFO] Result loaded from: {path}")
        return data
    except FileNotFoundError:
        print(f"[WARN] Result file not found: {path}")
        return None


def save_samples(samples, directory):
    """Save all collected samples (images + poses) for reproducibility.

    Args:
        samples: List of dicts with keys:
            'image': BGR numpy array
            'gripper2base': 4x4 numpy array
            'rvec_target2cam': 3x1 numpy array
            'tvec_target2cam': 3x1 numpy array
        directory: Output directory.
    """
    os.makedirs(directory, exist_ok=True)

    for i, s in enumerate(samples):
        prefix = os.path.join(directory, f"sample_{i:03d}")

        if s.get("image") is not None:
            cv2.imwrite(f"{prefix}_image.png", s["image"])

        np.save(f"{prefix}_gripper2base.npy", s["gripper2base"])
        np.save(f"{prefix}_rvec_t2c.npy", s["rvec_target2cam"])
        np.save(f"{prefix}_tvec_t2c.npy", s["tvec_target2cam"])

    print(f"[INFO] {len(samples)} samples saved to: {directory}")


def generate_report(best_name, best_R, best_t, best_error, all_results, num_samples,
                    eye_to_hand=False):
    """Generate a text calibration report.

    Returns:
        Report string.
    """
    T = np.eye(4)
    T[:3, :3] = best_R
    T[:3, 3:4] = best_t

    if eye_to_hand:
        calib_type = "Eye-to-Hand (camera fixed externally)"
        transform_label = "cam2base"
    else:
        calib_type = "Eye-in-Hand (camera on end-effector)"
        transform_label = "cam2gripper"

    lines = [
        "=" * 70,
        "  HAND-EYE CALIBRATION REPORT",
        f"  Type: {calib_type}",
        "=" * 70,
        f"  Samples used: {num_samples}",
        f"  Best method : {best_name} (error={best_error:.4f})",
        "",
        f"  {transform_label} transform:",
        matrix_to_pose_string(T),
        "",
        "  4x4 Matrix:",
    ]

    for row in T:
        lines.append("    " + " ".join(f"{v:12.6f}" for v in row))

    lines.append("")
    lines.append("  All methods comparison:")
    lines.append(f"  {'Method':<12} {'Error':>10} {'tx':>10} {'ty':>10} {'tz':>10}")
    lines.append("  " + "-" * 54)

    for name, (R, t, err) in all_results.items():
        if R is not None:
            tx, ty, tz = t.ravel()
            lines.append(f"  {name:<12} {err:10.4f} {tx:10.6f} {ty:10.6f} {tz:10.6f}")
        else:
            lines.append(f"  {name:<12} {'FAILED':>10}")

    lines.append("=" * 70)

    report = "\n".join(lines)

    report_path = os.path.join(OUTPUT_DIR, "calibration_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"[INFO] Report saved to: {report_path}")

    return report
