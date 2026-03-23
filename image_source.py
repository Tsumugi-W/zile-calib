"""Image capture module: live camera and file loading."""

import cv2
import numpy as np

from config import CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT


class CameraSource:
    """Live camera capture using OpenCV VideoCapture."""

    def __init__(self, camera_index=None):
        self.camera_index = camera_index if camera_index is not None else CAMERA_INDEX
        self.cap = None

    def open(self):
        """Open the camera device."""
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            print(f"[ERROR] Cannot open camera {self.camera_index}")
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        print(f"[INFO] Camera {self.camera_index} opened "
              f"({int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
              f"{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})")
        return True

    def capture_interactive(self):
        """Show live preview, press SPACE to capture, ESC to cancel.

        Returns:
            Captured image (BGR numpy array) or None if cancelled.
        """
        if self.cap is None or not self.cap.isOpened():
            if not self.open():
                return None

        print("[INFO] Live preview - press SPACE to capture, ESC to cancel")
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("[ERROR] Failed to read frame")
                return None

            cv2.imshow("Camera Preview (SPACE=capture, ESC=cancel)", frame)
            key = cv2.waitKey(30) & 0xFF

            if key == 27:  # ESC
                cv2.destroyWindow("Camera Preview (SPACE=capture, ESC=cancel)")
                return None
            elif key == 32:  # SPACE
                cv2.destroyWindow("Camera Preview (SPACE=capture, ESC=cancel)")
                return frame

    def release(self):
        """Release the camera."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            cv2.destroyAllWindows()


def load_image_from_file(path):
    """Load an image from disk.

    Args:
        path: Path to the image file.

    Returns:
        BGR image (numpy array) or None if failed.
    """
    img = cv2.imread(path)
    if img is None:
        print(f"[ERROR] Cannot load image: {path}")
        return None
    print(f"[INFO] Image loaded: {path} ({img.shape[1]}x{img.shape[0]})")
    return img


def show_image_with_confirm(image, window_name="Preview"):
    """Display an image and ask user to accept or reject.

    Press SPACE/ENTER to accept, ESC/Q to reject.

    Returns:
        True if accepted, False if rejected.
    """
    cv2.imshow(window_name, image)
    print(f"[INFO] Showing '{window_name}' - press ENTER to accept, ESC to reject")
    while True:
        key = cv2.waitKey(0) & 0xFF
        if key in (13, 32):  # ENTER or SPACE
            cv2.destroyWindow(window_name)
            return True
        elif key in (27, ord('q')):  # ESC or Q
            cv2.destroyWindow(window_name)
            return False
