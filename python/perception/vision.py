"""OpenCV visual perception pipeline for low-light preprocessing and feature extraction.

Note: Basic image processing (brightness, CLAHE, edge density) provides lightweight
visual cues only and is NOT equivalent to reliable standalone obstacle detection.
"""

from dataclasses import dataclass
import time
from typing import Optional, Tuple
import cv2
import numpy as np

from python.config.settings import VisionConfig
from python.hardware.camera import CameraInterface


@dataclass
class VisualFeatures:
    """Extracted visual cues from a single camera frame."""

    valid: bool
    timestamp: float
    source: str
    mean_brightness: float
    enhanced_brightness: float
    is_low_light: bool
    edge_density_left: float
    edge_density_center: float
    edge_density_right: float
    preferred_direction_hint: str  # "left", "center", "right", or "unknown"


class VisualPerception:
    """Modular OpenCV preprocessing and heuristic feature extraction pipeline."""

    def __init__(self, config: Optional[VisionConfig] = None) -> None:
        self.config = config or VisionConfig()
        if self.config.target_width <= 0 or self.config.target_height <= 0:
            raise ValueError("Vision target dimensions must be positive.")
        if self.config.blur_kernel_size % 2 == 0 or self.config.blur_kernel_size < 1:
            raise ValueError("blur_kernel_size must be a positive odd integer.")

        self._clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=self.config.clahe_grid_size,
        )

    def _is_valid_frame(self, frame: Optional[np.ndarray]) -> bool:
        if frame is None or not isinstance(frame, np.ndarray):
            return False
        if frame.size == 0 or frame.ndim not in (2, 3):
            return False
        if frame.shape[0] < 2 or frame.shape[1] < 2:
            return False
        return True

    def preprocess_frame(
        self, frame: Optional[np.ndarray]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float, float]:
        """Resize, convert to grayscale, denoise, and apply CLAHE enhancement.

        Returns:
            (gray_resized, enhanced_gray, raw_brightness, enhanced_brightness)
            or (None, None, 0.0, 0.0) if the input frame is invalid.
        """
        if not self._is_valid_frame(frame):
            return None, None, 0.0, 0.0

        assert frame is not None
        resized = cv2.resize(
            frame, (self.config.target_width, self.config.target_height)
        )
        if resized.ndim == 3:
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        else:
            gray = resized.astype(np.uint8, copy=False)

        raw_brightness = float(np.mean(gray))
        denoised = cv2.GaussianBlur(
            gray, (self.config.blur_kernel_size, self.config.blur_kernel_size), 0
        )
        enhanced = self._clahe.apply(denoised)
        enhanced_brightness = float(np.mean(enhanced))
        return gray, enhanced, raw_brightness, enhanced_brightness

    def extract_features(
        self,
        frame: Optional[np.ndarray],
        source: str = "unknown",
        timestamp: Optional[float] = None,
    ) -> VisualFeatures:
        """Extract low-light and sector edge-density cues from a camera frame."""
        ts = timestamp if timestamp is not None else time.time()
        gray, enhanced, raw_bright, enh_bright = self.preprocess_frame(frame)

        if gray is None or enhanced is None:
            return VisualFeatures(
                valid=False,
                timestamp=ts,
                source=source if source else "none",
                mean_brightness=0.0,
                enhanced_brightness=0.0,
                is_low_light=True,
                edge_density_left=0.0,
                edge_density_center=0.0,
                edge_density_right=0.0,
                preferred_direction_hint="unknown",
            )

        edges = cv2.Canny(enhanced, self.config.canny_low, self.config.canny_high)
        _, width = edges.shape
        third = max(1, width // 3)

        left_edges = edges[:, :third]
        center_edges = edges[:, third : 2 * third]
        right_edges = edges[:, 2 * third :]

        d_left = float(np.count_nonzero(left_edges) / left_edges.size)
        d_center = float(np.count_nonzero(center_edges) / center_edges.size)
        d_right = float(np.count_nonzero(right_edges) / right_edges.size)

        # Lower edge density is used only as a rough cue for less visual clutter
        densities = {"left": d_left, "center": d_center, "right": d_right}
        hint = min(densities, key=lambda k: densities[k])

        return VisualFeatures(
            valid=True,
            timestamp=ts,
            source=source,
            mean_brightness=round(raw_bright, 2),
            enhanced_brightness=round(enh_bright, 2),
            is_low_light=raw_bright < self.config.low_light_threshold,
            edge_density_left=round(d_left, 4),
            edge_density_center=round(d_center, 4),
            edge_density_right=round(d_right, 4),
            preferred_direction_hint=hint,
        )

    def process_camera(self, camera: CameraInterface) -> VisualFeatures:
        """Capture one frame from CameraInterface and extract VisualFeatures."""
        frame, valid, source = camera.read()
        if not valid:
            return self.extract_features(None, source="none")
        return self.extract_features(frame, source=source)
