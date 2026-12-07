"""Visual inspection and scene-condition analysis using Stage 3 OpenCV perception.

Limitations:
- Ordinary RGB/grayscale webcam processing cannot detect gases (methane, CO, O2),
  structural instability, dust/smoke reliably, or replace distance sensing.
- Edge density and obstacle-like regions are heuristic visual indicators only.
"""

from dataclasses import dataclass
import time
from typing import Literal, Optional
import cv2
import numpy as np

from python.config.settings import InspectionConfig, VisionConfig
from python.perception.vision import VisualFeatures, VisualPerception

VisualStatus = Literal[
    "VALID_VISUAL",
    "POOR_QUALITY",
    "POSSIBLE_VISUAL_OBSTRUCTION",
    "UNCERTAIN",
    "INVALID_FRAME",
]


@dataclass(frozen=True)
class VisualInspectionResult:
    """Structured visual inspection output for a single camera observation."""

    status: VisualStatus
    valid: bool
    timestamp: float
    source: str
    mean_brightness: float
    enhanced_brightness: float
    is_low_light: bool
    contrast_std: float
    clarity_score: float
    edge_density_left: float
    edge_density_center: float
    edge_density_right: float
    possible_obstacle_region: bool
    scene_change_score: Optional[float]
    scene_changed: bool
    notes: tuple[str, ...]
    features: VisualFeatures


class VisualInspector:
    """Analyzes webcam frames for brightness, contrast, clarity, scene change, and cues."""

    def __init__(
        self,
        inspection_config: Optional[InspectionConfig] = None,
        vision_config: Optional[VisionConfig] = None,
    ) -> None:
        self.config = inspection_config or InspectionConfig()
        self.vision = VisualPerception(config=vision_config)
        self._prev_gray: Optional[np.ndarray] = None

    def inspect(
        self,
        frame: Optional[np.ndarray],
        source: str = "unknown",
        timestamp: Optional[float] = None,
    ) -> VisualInspectionResult:
        """Inspect a BGR/gray camera frame and classify visual observation quality."""
        ts = timestamp if timestamp is not None else time.time()
        features = self.vision.extract_features(frame, source=source, timestamp=ts)
        gray, _, _, _ = self.vision.preprocess_frame(frame)

        if not features.valid or gray is None:
            return VisualInspectionResult(
                status="INVALID_FRAME",
                valid=False,
                timestamp=ts,
                source=features.source,
                mean_brightness=0.0,
                enhanced_brightness=0.0,
                is_low_light=True,
                contrast_std=0.0,
                clarity_score=0.0,
                edge_density_left=0.0,
                edge_density_center=0.0,
                edge_density_right=0.0,
                possible_obstacle_region=False,
                scene_change_score=None,
                scene_changed=False,
                notes=("Camera frame is missing or invalid.",),
                features=features,
            )

        contrast_std = round(float(np.std(gray)), 2)
        clarity_score = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)

        scene_change_score: Optional[float] = None
        scene_changed = False
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            diff = cv2.absdiff(gray, self._prev_gray)
            scene_change_score = round(float(np.mean(diff)), 2)
            scene_changed = scene_change_score >= self.config.scene_change_threshold
        self._prev_gray = gray.copy()

        is_low_light = features.mean_brightness < self.config.low_light_threshold
        low_contrast = contrast_std < self.config.min_contrast_std
        low_clarity = clarity_score < self.config.min_clarity_laplacian_var
        possible_obstruction = (
            features.edge_density_center >= self.config.high_center_edge_density
        )

        notes: list[str] = []
        if is_low_light:
            notes.append("Low-light conditions reduce visual reliability.")
        if low_contrast:
            notes.append("Image contrast is very low.")
        if low_clarity:
            notes.append("Image clarity/sharpness is low (possible blur or flat scene).")
        if possible_obstruction:
            notes.append(
                "Elevated visual edge density in center region (heuristic cue only)."
            )
        if scene_changed:
            notes.append("Noticeable visual scene change detected since previous frame.")

        if possible_obstruction and not (low_contrast and is_low_light):
            status: VisualStatus = "POSSIBLE_VISUAL_OBSTRUCTION"
        elif is_low_light or low_contrast:
            status = "POOR_QUALITY"
        elif low_clarity:
            status = "UNCERTAIN"
        else:
            status = "VALID_VISUAL"
            if not notes:
                notes.append("Visual observation quality is clear.")

        return VisualInspectionResult(
            status=status,
            valid=True,
            timestamp=ts,
            source=features.source,
            mean_brightness=features.mean_brightness,
            enhanced_brightness=features.enhanced_brightness,
            is_low_light=is_low_light,
            contrast_std=contrast_std,
            clarity_score=clarity_score,
            edge_density_left=features.edge_density_left,
            edge_density_center=features.edge_density_center,
            edge_density_right=features.edge_density_right,
            possible_obstacle_region=possible_obstruction,
            scene_change_score=scene_change_score,
            scene_changed=scene_changed,
            notes=tuple(notes),
            features=features,
        )
