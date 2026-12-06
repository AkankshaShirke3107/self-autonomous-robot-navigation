"""OpenCV camera interface with real webcam, video-file, and simulated fallbacks."""

from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np

from python.config.settings import CameraConfig


class CameraInterface:
    """Unified OpenCV camera interface for laptop USB webcam or simulated frames.

    Note: Simulated frames are synthetic RGB/BGR visual test images for software
    development only; they do NOT represent real thermal imagery.
    """

    def __init__(
        self,
        config: Optional[CameraConfig] = None,
        video_path: Optional[str] = None,
    ) -> None:
        self.config = config or CameraConfig()
        self.video_path = video_path
        self._cap: Optional[cv2.VideoCapture] = None
        self._source: str = "simulated"
        self._frame_counter: int = 0
        self._initialize_capture()

    def _initialize_capture(self) -> None:
        if self.video_path is not None:
            path = Path(self.video_path)
            if path.is_file():
                cap = cv2.VideoCapture(str(path))
                if cap.isOpened():
                    self._cap = cap
                    self._source = "video_file"
                    return
                cap.release()

        if self.config.prefer_hardware:
            cap = cv2.VideoCapture(self.config.camera_index)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
                self._cap = cap
                self._source = "webcam"
                return
            cap.release()

        self._cap = None
        self._source = "simulated"

    @property
    def source(self) -> str:
        """Active frame source: 'webcam', 'video_file', or 'simulated'."""
        return self._source

    def _generate_simulated_frame(self) -> np.ndarray:
        """Create a synthetic low-light BGR frame for offline software testing."""
        w, h = self.config.frame_width, self.config.frame_height
        # Dark tunnel-like background (torch-lit center gradient)
        frame = np.full((h, w, 3), 18, dtype=np.uint8)

        center_x = w // 2 + int(25 * np.sin(self._frame_counter * 0.25))
        center_y = h // 2
        cv2.circle(frame, (center_x, center_y), min(w, h) // 3, (45, 45, 50), -1)

        # Simple obstacle silhouette shifting slightly across frames
        obs_x = (w // 4 + self._frame_counter * 6) % max(w - 40, 41)
        cv2.rectangle(frame, (obs_x, h // 2), (obs_x + 36, h - 25), (30, 60, 120), -1)

        cv2.putText(
            frame,
            f"SIMULATED CAM #{self._frame_counter}",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (180, 220, 180),
            1,
            cv2.LINE_AA,
        )
        return frame

    def read(self) -> Tuple[Optional[np.ndarray], bool, str]:
        """Read one BGR frame and return (frame, is_valid, source)."""
        self._frame_counter += 1

        if self._cap is not None and self._cap.isOpened():
            ok, frame = self._cap.read()
            if ok and frame is not None and frame.size > 0:
                resized = cv2.resize(
                    frame, (self.config.frame_width, self.config.frame_height)
                )
                return resized, True, self._source

            # Loop video file cleanly if it reaches the end
            if self._source == "video_file":
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
                if ok and frame is not None and frame.size > 0:
                    resized = cv2.resize(
                        frame, (self.config.frame_width, self.config.frame_height)
                    )
                    return resized, True, self._source

            # Fallback to simulated frame if hardware stream drops
            self.release()
            self._source = "simulated"

        return self._generate_simulated_frame(), True, "simulated"

    def release(self) -> None:
        """Release any open OpenCV VideoCapture resource."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "CameraInterface":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
