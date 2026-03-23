#!/usr/bin/env python3
"""Hand-Eye Calibration - Interactive CLI Tool.

Usage:
    python hand_eye_calib.py board                          Generate printable ChArUco board
    python hand_eye_calib.py intrinsic                      Run camera intrinsic calibration
    python hand_eye_calib.py run                            Eye-in-hand calibration (default)
    python hand_eye_calib.py run --mode eye-to-hand         Eye-to-hand calibration
    python hand_eye_calib.py run --no-live                  File-only mode (no live camera)
"""

import argparse
import os
import sys

import cv2
import numpy as np

from config import (
    get_charuco_board,
    CAMERA_INDEX,
    MIN_SAMPLES,
    RECOMMENDED_SAMPLES,
    SAMPLES_DIR,
    INTRINSICS_PATH,
)
from charuco_detector import (
    generate_board_image,
    detect_charuco,
    draw_charuco_detection,
    calibrate_camera_intrinsics,
    save_intrinsics,
    load_intrinsics,
    estimate_board_pose,
)
from image_source import CameraSource, load_image_from_file, show_image_with_confirm
from pose_input import input_pose_interactive, extract_Rt, _print_matrix
from solver import solve_hand_eye, pick_best_result, print_results
from result_io import (
    save_hand_eye_result,
    save_samples,
    generate_report,
    matrix_to_pose_string,
)



def cmd_generate_board(args):
    """Generate and save a printable ChArUco board image."""
    generate_board_image()


def ensure_intrinsics(args):
    """Load or calibrate camera intrinsics. Returns (camera_matrix, dist_coeffs)."""
    # Try loading existing intrinsics
    cam_mtx, dist = load_intrinsics()
    if cam_mtx is not None:
        print(f"  Camera matrix:\n{cam_mtx}")
        choice = input("  Use existing intrinsics? (Y/n): ").strip().lower()
        if choice != "n":
            return cam_mtx, dist
        print("[INFO] Will recalibrate intrinsics.")

    # Collect calibration images
    print("\n" + "=" * 60)
    print("  Camera Intrinsic Calibration")
    print("  Collect at least 10 images of ChArUco board at various angles.")
    print("  [c] capture from camera  [f] load from file  [d] done  [q] quit")
    print("=" * 60)

    no_live = getattr(args, "no_live", False)
    camera = None
    if not no_live:
        camera = CameraSource(getattr(args, "camera", CAMERA_INDEX))

    images = []
    while True:
        print(f"\n  Collected: {len(images)} images")
        cmd = input("  > ").strip().lower()

        if cmd == "q":
            return None, None

        if cmd == "d":
            if len(images) < 3:
                print(f"  [WARN] Need at least 3 images, have {len(images)}.")
                continue
            break

        if cmd == "c":
            if no_live or camera is None:
                print("  [WARN] Live camera disabled. Use [f] to load file.")
                continue
            img = camera.capture_interactive()
            if img is not None:
                corners, ids = detect_charuco(img)
                if corners is not None:
                    vis = draw_charuco_detection(img, corners, ids)
                    if show_image_with_confirm(vis, "Intrinsic - Confirm?"):
                        images.append(img)
                        print(f"  [OK] Image accepted ({len(ids)} corners)")
                    else:
                        print("  [INFO] Image rejected.")
                else:
                    print("  [WARN] No ChArUco detected, try again.")

        elif cmd == "f":
            path = input("  Image path: ").strip()
            img = load_image_from_file(path)
            if img is not None:
                corners, ids = detect_charuco(img)
                if corners is not None:
                    vis = draw_charuco_detection(img, corners, ids)
                    if show_image_with_confirm(vis, "Intrinsic - Confirm?"):
                        images.append(img)
                        print(f"  [OK] Image accepted ({len(ids)} corners)")
                    else:
                        print("  [INFO] Image rejected.")
                else:
                    print("  [WARN] No ChArUco detected in this image.")

    if camera:
        camera.release()

    # Run calibration
    print("\n[INFO] Running intrinsic calibration...")
    cam_mtx, dist, err = calibrate_camera_intrinsics(images)
    if cam_mtx is None:
        print("[ERROR] Intrinsic calibration failed.")
        return None, None

    save_intrinsics(cam_mtx, dist)
    return cam_mtx, dist


def collect_one_sample(camera, camera_matrix, dist_coeffs, no_live=False):
    """Collect a single calibration sample. Returns sample dict or None."""
    # Step 1: Get image
    image = None
    while image is None:
        if no_live:
            mode = "f"
        else:
            mode = input("  Image source - [c]amera / [f]ile / [q]uit: ").strip().lower()

        if mode == "q":
            return None
        elif mode == "c":
            if camera is None:
                print("  [WARN] No camera available.")
                continue
            image = camera.capture_interactive()
        elif mode == "f":
            path = input("  Image path: ").strip()
            image = load_image_from_file(path)
        else:
            print("  Invalid option.")
            continue

    # Step 2: Detect ChArUco and show overlay
    corners, ids = detect_charuco(image)
    if corners is None:
        print("  [ERROR] ChArUco detection failed. Sample aborted.")
        return None

    vis = draw_charuco_detection(image, corners, ids)

    # Draw board pose axes if possible
    rvec, tvec = estimate_board_pose(image, camera_matrix, dist_coeffs)
    if rvec is not None:
        # OpenCV >= 4.1.1 uses drawFrameAxes(), older versions use aruco.drawAxis()
        if hasattr(cv2, "drawFrameAxes"):
            cv2.drawFrameAxes(vis, camera_matrix, dist_coeffs, rvec, tvec, 0.03)
        else:
            cv2.aruco.drawAxis(vis, camera_matrix, dist_coeffs, rvec, tvec, 0.03)

    if not show_image_with_confirm(vis, f"Sample - {len(ids)} corners detected, accept?"):
        print("  [INFO] Image rejected.")
        return None

    if rvec is None:
        print("  [ERROR] Board pose estimation failed. Sample aborted.")
        return None

    print(f"  [OK] Board detected: {len(ids)} corners")
    print(f"  Target-to-camera tvec: {tvec.ravel()}")

    # Step 3: Input end-effector pose
    gripper2base = input_pose_interactive()
    if gripper2base is None:
        print("  [INFO] Pose input cancelled. Sample aborted.")
        return None

    R_g2b, t_g2b = extract_Rt(gripper2base)

    sample = {
        "image": image,
        "gripper2base": gripper2base,
        "R_gripper2base": R_g2b,
        "t_gripper2base": t_g2b,
        "rvec_target2cam": rvec,
        "tvec_target2cam": tvec,
        "R_target2cam": cv2.Rodrigues(rvec)[0],
        "t_target2cam": tvec,
        "num_corners": len(ids),
    }

    print("  [OK] Sample collected successfully.")
    return sample


def run_calibration(samples, eye_to_hand=False):
    """Run hand-eye solver on collected samples and output results."""
    n = len(samples)
    mode_str = "eye-to-hand" if eye_to_hand else "eye-in-hand"
    print(f"\n[INFO] Running hand-eye calibration ({mode_str}) with {n} samples...")

    R_g2b_list = [s["R_gripper2base"] for s in samples]
    t_g2b_list = [s["t_gripper2base"] for s in samples]
    R_t2c_list = [s["R_target2cam"] for s in samples]
    t_t2c_list = [s["t_target2cam"] for s in samples]

    results = solve_hand_eye(R_g2b_list, t_g2b_list, R_t2c_list, t_t2c_list,
                             eye_to_hand=eye_to_hand)
    print_results(results, eye_to_hand=eye_to_hand)

    best_name, best_R, best_t, best_error = pick_best_result(results)
    if best_name is None:
        print("[ERROR] All methods failed. Cannot produce a result.")
        return

    # Build 4x4 matrix for display
    T_best = np.eye(4)
    T_best[:3, :3] = best_R
    T_best[:3, 3:4] = best_t

    transform_label = "cam2base" if eye_to_hand else "cam2gripper"
    print(f"\n  Best result ({best_name}, {transform_label}):")
    print(matrix_to_pose_string(T_best))

    # Save results
    save_hand_eye_result(best_R, best_t, best_name, best_error, results,
                         eye_to_hand=eye_to_hand)
    save_samples(samples, SAMPLES_DIR)
    report = generate_report(best_name, best_R, best_t, best_error, results, n,
                             eye_to_hand=eye_to_hand)
    print(f"\n{report}")


def cmd_intrinsic(args):
    """Subcommand: run intrinsic calibration only."""
    cam_mtx, dist = ensure_intrinsics(args)
    if cam_mtx is not None:
        print("[INFO] Intrinsic calibration complete.")


def cmd_run(args):
    """Subcommand: full hand-eye calibration session."""
    eye_to_hand = (args.mode == "eye-to-hand")
    if eye_to_hand:
        mode_title = "Eye-to-Hand (camera fixed, board on gripper)"
    else:
        mode_title = "Eye-in-Hand (camera on gripper, board fixed)"

    print("\n" + "=" * 60)
    print(f"  Hand-Eye Calibration ({mode_title})")
    print("=" * 60)

    # Step 1: Ensure intrinsics
    cam_mtx, dist = ensure_intrinsics(args)
    if cam_mtx is None:
        print("[ERROR] Cannot proceed without camera intrinsics.")
        return

    # Step 2: Setup camera
    no_live = args.no_live
    camera = None
    if not no_live:
        camera = CameraSource(args.camera)

    # Step 3: Interactive collection loop
    samples = []

    MENU = """
  ──────────────────────────────────────────────
  Samples: {n}  (min={min}, recommended={rec})
  ──────────────────────────────────────────────
  [a] Add sample       [d] Delete last sample
  [v] View all samples [c] Calibrate (need >= {min})
  [s] Save samples     [q] Quit
  ──────────────────────────────────────────────"""

    while True:
        print(MENU.format(n=len(samples), min=MIN_SAMPLES, rec=RECOMMENDED_SAMPLES))
        cmd = input("  > ").strip().lower()

        if cmd == "a":
            print(f"\n  --- Collecting sample #{len(samples) + 1} ---")
            if eye_to_hand:
                print("  Move the robot (board on gripper) to a NEW pose, keep it visible to the fixed camera.")
            else:
                print("  Move the robot to a NEW pose, keep the ChArUco board visible.")
            sample = collect_one_sample(camera, cam_mtx, dist, no_live)
            if sample is not None:
                samples.append(sample)
                print(f"  Total samples: {len(samples)}")
            else:
                print("  [INFO] Sample not added.")

        elif cmd == "d":
            if not samples:
                print("  [WARN] No samples to delete.")
            else:
                removed = samples.pop()
                t = removed["t_gripper2base"].ravel()
                print(f"  [OK] Removed last sample (gripper t=[{t[0]:.4f}, {t[1]:.4f}, {t[2]:.4f}])")

        elif cmd == "v":
            if not samples:
                print("  [INFO] No samples yet.")
            else:
                print(f"\n  {'#':>3}  {'Corners':>7}  {'Gripper tx':>10}  {'Gripper ty':>10}  {'Gripper tz':>10}  {'Target tz':>10}")
                print("  " + "-" * 65)
                for i, s in enumerate(samples):
                    tg = s["t_gripper2base"].ravel()
                    tt = s["t_target2cam"].ravel()
                    print(f"  {i:3d}  {s['num_corners']:7d}  {tg[0]:10.4f}  {tg[1]:10.4f}  {tg[2]:10.4f}  {tt[2]:10.4f}")

        elif cmd == "c":
            if len(samples) < MIN_SAMPLES:
                print(f"  [WARN] Need at least {MIN_SAMPLES} samples, have {len(samples)}.")
                continue
            if len(samples) < RECOMMENDED_SAMPLES:
                print(f"  [NOTE] Have {len(samples)} samples, {RECOMMENDED_SAMPLES} recommended.")
                go = input("  Proceed anyway? (Y/n): ").strip().lower()
                if go == "n":
                    continue
            run_calibration(samples, eye_to_hand=eye_to_hand)

        elif cmd == "s":
            if not samples:
                print("  [WARN] No samples to save.")
            else:
                save_samples(samples, SAMPLES_DIR)

        elif cmd == "q":
            if samples:
                confirm = input("  You have unsaved data. Quit? (y/N): ").strip().lower()
                if confirm != "y":
                    continue
            break

        else:
            print("  [WARN] Unknown command. Use a/d/v/c/s/q.")

    if camera:
        camera.release()
    print("[INFO] Session ended.")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Hand-Eye Calibration - Interactive CLI (Eye-in-Hand / Eye-to-Hand)"
    )
    sub = parser.add_subparsers(dest="command")

    # board
    sub.add_parser("board", help="Generate printable ChArUco board image")

    # intrinsic
    p_intr = sub.add_parser("intrinsic", help="Run camera intrinsic calibration")
    p_intr.add_argument("--camera", type=int, default=CAMERA_INDEX, help="Camera index")

    # run
    p_run = sub.add_parser("run", help="Full hand-eye calibration session")
    p_run.add_argument("--camera", type=int, default=CAMERA_INDEX, help="Camera index")
    p_run.add_argument("--no-live", action="store_true", help="Disable live camera, file-only mode")
    p_run.add_argument("--mode", choices=["eye-in-hand", "eye-to-hand"], default="eye-in-hand",
                       help="Calibration mode (default: eye-in-hand)")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "board":
        cmd_generate_board(args)
    elif args.command == "intrinsic":
        cmd_intrinsic(args)
    elif args.command == "run":
        cmd_run(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
