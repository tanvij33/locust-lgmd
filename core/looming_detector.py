"""Looming detection, angular expansion estimation, and time-to-contact (tau) calculation.

Mathematical basis:
    For an approaching rigid object of half-size R at distance Z(t) moving
    with relative approach speed v = -dZ/dt:
        theta(t) = 2 * arctan(R / Z(t))       (apparent angular size)
        tau(t)   = theta(t) / theta_dot(t)    (first-order time-to-contact)

Safeguards & Trajectory Discrimination:
    - When theta_dot <= min_expansion_rate, tau is undefined (None) to avoid
      division-by-zero or spurious spikes during static/receding/lateral motion.
    - Not every expanding object is on a collision course: we track the
      centroid trajectory (cx, cy) and project its lateral offset at t + tau
      to distinguish direct collision paths from off-axis near-misses.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

import cv2
import numpy as np


@dataclass
class LoomingConfig:
    """Configuration for looming detection and TTC estimation."""

    horizontal_fov_deg: float = 60.0
    min_contour_area: int = 24  # Minimum pixels at processing resolution
    history_window: int = 5  # Frames for smoothed theta_dot and velocity
    min_expansion_rate: float = 0.015  # rad/s threshold to count as expanding
    max_ttc_s: float = 25.0
    min_ttc_s: float = 0.05
    collision_corridor_radius: float = 0.30  # Normalized distance from frame center [0, 0.7]
    activity_mask_threshold: float = 0.06


@dataclass
class LoomingEstimate:
    """Per-frame looming and time-to-contact estimate."""

    angular_size_rad: float  # theta
    expansion_rate_rad_s: float  # theta_dot
    ttc_seconds: Optional[float]  # tau = theta / theta_dot
    is_approaching: bool
    is_collision_course: bool
    path_intersection_score: float  # [0, 1] higher = closer to observer's path
    looming_confidence: float  # [0, 1]
    dominant_bbox: Optional[Tuple[int, int, int, int]]  # (x, y, w, h) in processing coords
    centroid_norm: Optional[Tuple[float, float]]  # (cx, cy) in [0, 1]


class LoomingDetector:
    """Estimates visual expansion rate, time-to-contact, and trajectory intersection."""

    def __init__(self, config: Optional[LoomingConfig] = None) -> None:
        self.config = config or LoomingConfig()
        self._theta_history: Deque[Tuple[float, float]] = deque(maxlen=self.config.history_window)
        self._centroid_history: Deque[Tuple[float, float, float]] = deque(
            maxlen=self.config.history_window
        )
        self._elapsed_s: float = 0.0

    def reset(self) -> None:
        """Reset temporal tracking buffers."""
        self._theta_history.clear()
        self._centroid_history.clear()
        self._elapsed_s = 0.0

    def update(
        self,
        activity_map: np.ndarray,
        fps: float = 30.0,
        whole_field_motion: bool = False,
    ) -> LoomingEstimate:
        """Estimate angular expansion and time-to-contact from an activity map.

        Args:
            activity_map: 2D float32 map in [0, 1] (e.g. LGMD post-inhibition map).
            fps: Frame rate in Hz.
            whole_field_motion: Flag from FFI indicating global camera motion.
        """
        dt = 1.0 / max(fps, 1.0)
        self._elapsed_s += dt
        h, w = activity_map.shape[:2]

        mask = (activity_map > self.config.activity_mask_threshold).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = [c for c in contours if cv2.contourArea(c) >= self.config.min_contour_area]

        if not valid_contours or whole_field_motion:
            return LoomingEstimate(
                angular_size_rad=0.0,
                expansion_rate_rad_s=0.0,
                ttc_seconds=None,
                is_approaching=False,
                is_collision_course=False,
                path_intersection_score=0.0,
                looming_confidence=0.0,
                dominant_bbox=None,
                centroid_norm=None,
            )

        # Select largest coherent contour
        dominant = max(valid_contours, key=cv2.contourArea)
        area = float(cv2.contourArea(dominant))
        bx, by, bw, bh = cv2.boundingRect(dominant)

        # Equivalent diameter -> apparent angular size
        eq_diameter_px = 2.0 * np.sqrt(area / np.pi)
        fov_rad = np.deg2rad(self.config.horizontal_fov_deg)
        focal_px = (w * 0.5) / max(np.tan(fov_rad * 0.5), 1e-5)
        theta = float(2.0 * np.arctan2(eq_diameter_px * 0.5, focal_px))

        cx_norm = float((bx + bw * 0.5) / max(w, 1))
        cy_norm = float((by + bh * 0.5) / max(h, 1))

        self._theta_history.append((self._elapsed_s, theta))
        self._centroid_history.append((self._elapsed_s, cx_norm, cy_norm))

        theta_dot = self._estimate_theta_dot()
        is_approaching = theta_dot >= self.config.min_expansion_rate

        ttc: Optional[float] = None
        if is_approaching and theta > 1e-4:
            raw_ttc = theta / theta_dot
            ttc = float(np.clip(raw_ttc, self.config.min_ttc_s, self.config.max_ttc_s))

        path_score, is_collision_course = self._evaluate_trajectory_intersection(
            cx_norm, cy_norm, ttc
        )

        # Confidence combines normalized expansion rate, angular size, and path alignment
        exp_strength = float(np.clip(theta_dot / 0.25, 0.0, 1.0))
        size_factor = float(np.clip(theta / 0.35, 0.15, 1.0))
        looming_conf = float(
            np.clip(exp_strength * (0.55 + 0.45 * size_factor) * (0.4 + 0.6 * path_score), 0.0, 1.0)
        ) if is_approaching else 0.0

        return LoomingEstimate(
            angular_size_rad=theta,
            expansion_rate_rad_s=theta_dot,
            ttc_seconds=ttc,
            is_approaching=is_approaching,
            is_collision_course=is_collision_course if is_approaching else False,
            path_intersection_score=path_score,
            looming_confidence=looming_conf,
            dominant_bbox=(int(bx), int(by), int(bw), int(bh)),
            centroid_norm=(cx_norm, cy_norm),
        )

    def _estimate_theta_dot(self) -> float:
        """Compute smoothed d(theta)/dt over the recent history window via linear fit."""
        if len(self._theta_history) < 2:
            return 0.0
        times = np.array([item[0] for item in self._theta_history], dtype=np.float64)
        thetas = np.array([item[1] for item in self._theta_history], dtype=np.float64)
        t_centered = times - np.mean(times)
        denom = float(np.sum(t_centered**2))
        if denom <= 1e-9:
            return 0.0
        slope = float(np.sum(t_centered * (thetas - np.mean(thetas))) / denom)
        return slope

    def _evaluate_trajectory_intersection(
        self, cx_norm: float, cy_norm: float, ttc: Optional[float]
    ) -> Tuple[float, bool]:
        """Estimate whether the object's trajectory intersects the observer's central path."""
        dist_now = float(np.hypot(cx_norm - 0.5, cy_norm - 0.5))
        if len(self._centroid_history) >= 2 and ttc is not None:
            t0, x0, y0 = self._centroid_history[0]
            t1, x1, y1 = self._centroid_history[-1]
            dt = max(t1 - t0, 1e-4)
            vx = (x1 - x0) / dt
            vy = (y1 - y0) / dt
            # Project short-horizon future position (capped at 1.5s to avoid noisy extrapolation)
            horizon = min(ttc, 1.5)
            proj_x = float(np.clip(cx_norm + vx * horizon, 0.0, 1.0))
            proj_y = float(np.clip(cy_norm + vy * horizon, 0.0, 1.0))
            dist_proj = float(np.hypot(proj_x - 0.5, proj_y - 0.5))
            effective_dist = 0.5 * dist_now + 0.5 * dist_proj
        else:
            effective_dist = dist_now

        corridor = self.config.collision_corridor_radius
        path_score = float(np.clip(1.0 - (effective_dist / max(corridor * 1.8, 1e-4)), 0.0, 1.0))
        is_intersecting = effective_dist <= corridor
        return path_score, is_intersecting
