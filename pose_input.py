"""4x4 homogeneous transformation matrix input and parsing."""

import numpy as np


def parse_matrix_4x4(text):
    """Parse a 4x4 matrix from user text input.

    Supports formats:
      - Space/comma separated rows (one row per line or all in one line)
      - Numpy-style: [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
      - Semicolon separated rows: 1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1

    Args:
        text: Raw text input from user.

    Returns:
        4x4 numpy array or None if parsing fails.
    """
    text = text.strip()

    # Remove numpy-style brackets
    text = text.replace("[", " ").replace("]", " ")

    # Replace semicolons with newlines
    text = text.replace(";", "\n")

    # Replace commas with spaces
    text = text.replace(",", " ")

    # Split into numbers
    tokens = text.split()

    try:
        values = [float(t) for t in tokens]
    except ValueError:
        print("[ERROR] Cannot parse numbers from input.")
        return None

    if len(values) != 16:
        print(f"[ERROR] Expected 16 values for 4x4 matrix, got {len(values)}.")
        return None

    matrix = np.array(values, dtype=np.float64).reshape(4, 4)
    return matrix


def validate_transform_matrix(matrix, tolerance=0.05):
    """Validate that a 4x4 matrix is a valid homogeneous transformation.

    Checks:
      1. Shape is 4x4
      2. Last row is [0, 0, 0, 1]
      3. Upper-left 3x3 is a valid rotation matrix (orthogonal, det=+1)

    Args:
        matrix: 4x4 numpy array.
        tolerance: Allowed deviation for numerical checks.

    Returns:
        (is_valid, error_message). is_valid=True if matrix is valid.
    """
    if matrix.shape != (4, 4):
        return False, f"Shape is {matrix.shape}, expected (4, 4)"

    last_row = matrix[3, :]
    expected_last = np.array([0, 0, 0, 1])
    if not np.allclose(last_row, expected_last, atol=tolerance):
        return False, f"Last row is {last_row}, expected [0, 0, 0, 1]"

    R = matrix[:3, :3]

    # Check orthogonality: R^T * R should be identity
    RtR = R.T @ R
    ortho_error = np.linalg.norm(RtR - np.eye(3))
    if ortho_error > tolerance:
        return False, f"Rotation matrix not orthogonal (error={ortho_error:.6f})"

    # Check determinant is +1 (proper rotation, not reflection)
    det = np.linalg.det(R)
    if abs(det - 1.0) > tolerance:
        return False, f"Rotation matrix determinant is {det:.6f}, expected +1"

    return True, "OK"


def extract_Rt(matrix):
    """Extract rotation matrix and translation vector from 4x4 transform.

    Args:
        matrix: 4x4 homogeneous transformation matrix.

    Returns:
        (R, t) where R is 3x3 numpy array, t is 3x1 numpy array.
    """
    R = matrix[:3, :3].copy()
    t = matrix[:3, 3:4].copy()  # shape (3, 1)
    return R, t


def input_pose_interactive():
    """Interactively prompt user to input a 4x4 transformation matrix.

    Returns:
        4x4 numpy array or None if user cancels.
    """
    print("\n" + "=" * 60)
    print("Input end-effector pose (4x4 homogeneous transformation matrix)")
    print("  gripper-to-base (end-effector frame in base frame)")
    print("  Supported formats:")
    print("    - 16 numbers (space/comma separated, row-major)")
    print("    - 4 lines, 4 numbers per line")
    print("    - numpy style: [[...],[...],[...],[...]]")
    print("  Type 'cancel' to abort.")
    print("=" * 60)

    lines = []
    token_count = 0

    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] Input cancelled.")
            return None

        if line.lower() in ("cancel", "q", "quit"):
            print("[INFO] Input cancelled.")
            return None

        if not line:
            continue

        lines.append(line)

        # Count tokens so far
        joined = " ".join(lines)
        temp = joined.replace("[", " ").replace("]", " ").replace(",", " ").replace(";", " ")
        token_count = len(temp.split())

        if token_count >= 16:
            break

    text = "\n".join(lines)
    matrix = parse_matrix_4x4(text)

    if matrix is None:
        return None

    is_valid, msg = validate_transform_matrix(matrix)
    if not is_valid:
        print(f"[WARN] Matrix validation failed: {msg}")
        print("  Input matrix:")
        print(f"{matrix}")
        confirm = input("  Use this matrix anyway? (y/N): ").strip().lower()
        if confirm != "y":
            return None
        print("  [INFO] Using matrix despite validation warning.")

    print(f"\n  Parsed 4x4 matrix:")
    _print_matrix(matrix)

    return matrix


def _print_matrix(matrix):
    """Pretty-print a 4x4 matrix."""
    for row in matrix:
        print("  " + " ".join(f"{v:12.6f}" for v in row))
