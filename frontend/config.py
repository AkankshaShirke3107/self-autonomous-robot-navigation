"""Frontend configuration, industrial color tokens, and page registry."""

from dataclasses import dataclass
from typing import Dict, Tuple

APP_TITLE = "Mine Inspection System"
APP_SUBTITLE = "Robotics Monitoring Platform"
APP_VERSION = "v8.1.0-sim"

# Restrained light-mode industrial color system
PALETTE: Dict[str, str] = {
    "bg_main": "#F5F7FA",
    "surface": "#FFFFFF",
    "navy_primary": "#17365D",
    "navy_secondary": "#24476B",
    "text_primary": "#172B4D",
    "text_secondary": "#667085",
    "border": "#E1E6ED",
    "status_normal_fg": "#1B6E43",
    "status_normal_bg": "#EDF7F1",
    "status_normal_bd": "#B9DFCA",
    "status_caution_fg": "#9A6700",
    "status_caution_bg": "#FFF8E6",
    "status_caution_bd": "#F0D58C",
    "status_warning_fg": "#B54708",
    "status_warning_bg": "#FFF2E8",
    "status_warning_bd": "#F6C29F",
    "status_critical_fg": "#9E2A2B",
    "status_critical_bg": "#FDF0F0",
    "status_critical_bd": "#EABEC0",
    "status_unknown_fg": "#475467",
    "status_unknown_bg": "#F2F4F7",
    "status_unknown_bd": "#D0D5DD",
}


@dataclass(frozen=True)
class PageSpec:
    """Metadata for a single dashboard navigation view."""

    key: str
    title: str
    description: str
    icon_name: str


PAGES: Tuple[PageSpec, ...] = (
    PageSpec(
        key="overview",
        title="Overview",
        description="Operational inspection state, camera preview, forward obstacle clearance, and navigation status.",
        icon_name="grid",
    ),
    PageSpec(
        key="live_monitoring",
        title="Live Monitoring",
        description="OpenCV visual perception diagnostics, ultrasonic/GY-906 sensor telemetry, and data freshness.",
        icon_name="activity",
    ),
    PageSpec(
        key="navigation_safety",
        title="Navigation & Safety",
        description="Controller action requests versus SafetyController enforcement, overrides, and safety event history.",
        icon_name="shield",
    ),
    PageSpec(
        key="inspection_reports",
        title="Inspection Reports",
        description="Recorded Stage 6 inspection reports, reliability breakdowns, and verified JSON/text exports.",
        icon_name="file",
    ),
    PageSpec(
        key="system_information",
        title="System Information",
        description="Verified software modules, disabled hardware configuration, and mandatory operational limitations.",
        icon_name="cpu",
    ),
)

STATUS_STYLE_KEY: Dict[str, str] = {
    "NORMAL OBSERVATIONS": "normal",
    "CAUTION": "caution",
    "WARNING": "warning",
    "CRITICAL": "critical",
    "INSUFFICIENT DATA": "unknown",
    "KNOWN": "normal",
    "UNCERTAIN": "caution",
    "UNKNOWN": "unknown",
    "CLEAR": "normal",
    "OBSTACLE_DETECTED": "warning",
    "CRITICAL_STOP": "critical",
    "UNKNOWN_INVALID": "unknown",
    "VALID_VISUAL": "normal",
    "POOR_QUALITY": "caution",
    "POSSIBLE_VISUAL_OBSTRUCTION": "warning",
    "INVALID_FRAME": "unknown",
    "NORMAL": "normal",
    "ELEVATED": "warning",
    "HIGH_ANOMALY": "critical",
    "UNAVAILABLE": "unknown",
    "DISABLED": "unknown",
    "DISARMED": "unknown",
    "SIMULATED": "caution",
}
