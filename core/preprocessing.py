"""Image preprocessing and photoreceptor/lamina ON-OFF channel decomposition.

Biological inspiration:
    In the locust optic lobe, photoreceptors sample luminance and pass signals
    to lamina monopolar cells (L1/L2), which split temporal luminance changes
    into half-wave rectified ON (brightening) and OFF (darkening) pathways.

Engineering approximations:
    - Continuous retinal sampling is approximated by resizing frames to a
      uniform processing resolution (default 160x120) and converting to grayscale.
    - Spatial low-pass filtering uses a 2D Gaussian kernel to suppress sensor noise.
    - Temporal high-pass filtering is approximated by first-order discrete frame
      differencing (I_t - I_{t-1}).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class PreprocessingConfig:
    """Configuration for retinal/lamina preprocessing."""

    target_size: Tuple[int, int] = (160, 120)  # (width, height)
    gaussian_ksize: Tuple[int, int] = (5, 5)
    gaussian_sigma: float = 1.0
    activity_threshold: float = 0.03  # Normalized [0, 1] threshold for active pixels


@dataclass
class PreprocessedFrame:
    """Container for preprocessed frame outputs and basic motion statistics."""

    resized_bgr: np.ndarray
    gray: np.ndarray  # float32 in [0, 1]
    blurred: np.ndarray  # float32 in [0, 1]
    temporal_diff: np.ndarray  # signed float32 in [-1, 1]
    on_channel: np.ndarray  # float32 in [0, 1]
    off_channel: np.ndarray  # float32 in [0, 1]
    combined_activity: np.ndarray  # float32 in [0, 1]
    mean_activity: float
    active_pixel_ratio: float
    motion_centroid: Optional[Tuple[float, float]]  # normalized (x, y) in [0, 1]
    visualization_bgr: np.ndarray  # uint8 BGR visualization of ON/OFF channels


class FramePreprocessor:
    """Stateful frame preprocessor computing ON/OFF visual activity channels."""

    def __init__(self, config: Optional[PreprocessingConfig] = None) -> None:
        self.config = config or PreprocessingConfig()
        self._prev_blurred: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Reset temporal state between videos or simulation runs."""
        self._prev_blurred = None

    def process(self, frame_bgr: np.ndarray) -> PreprocessedFrame:
        """Process a single BGR video frame into ON/OFF channels and motion metrics.

        Args:
            frame_bgr: Input frame in BGR uint8 format.

        Returns:
            PreprocessedFrame containing normalized channels and diagnostics.

        Raises:
            ValueError: If the input frame is empty or has invalid dimensions.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame is empty or None.")
        if frame_bgr.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D image array, got shape {frame_bgr.shape}.")

        w, h = self.config.target_size
        if frame_bgr.ndim == 2:
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)

        resized = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)
        gray_u8 = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        gray = gray_u8.astype(np.float32) / 255.0

        kx, ky = self.config.gaussian_ksize
        kx = kx if kx % 2 == 1 else kx + 1
        ky = ky if ky % 2 == 1 else ky + 1
        blurred = cv2.GaussianBlur(gray, (kx, ky), sigmaX=self.config.gaussian_sigma)

        if self._prev_blurred is None or self._prev_blurred.shape != blurred.shape:
            temporal_diff = np.zeros_like(blurred, dtype=np.float32)
        else:
            temporal_diff = blurred - self._prev_blurred

        self._prev_blurred = blurred.copy()

        # Biological ON (luminance increment) and OFF (luminance decrement) pathways
        on_channel = np.clip(temporal_diff, 0.0, 1.0)
        off_channel = np.clip(-temporal_diff, 0.0, 1.0)
        combined = np.clip(on_channel + off_channel, 0.0, 1.0)

        active_mask = combined > self.config.activity_threshold
        active_pixel_ratio = float(np.mean(active_mask))
        mean_activity = float(np.mean(combined))

        centroid = self._compute_motion_centroid(combined, active_mask)
        vis_bgr = self._render_on_off_visualization(on_channel, off_channel, centroid)

        return PreprocessedFrame(
            resized_bgr=resized,
            gray=gray,
            blurred=blurred,
            temporal_diff=temporal_diff,
            on_channel=on_channel,
            off_channel=off_channel,
            combined_activity=combined,
            mean_activity=mean_activity,
            active_pixel_ratio=active_pixel_ratio,
            motion_centroid=centroid,
            visualization_bgr=vis_bgr,
        )

    @staticmethod
    def _compute_motion_centroid(
        combined: np.ndarray, active_mask: np.ndarray
    ) -> Optional[Tuple[float, float]]:
        """Compute intensity-weighted centroid of active motion in normalized [0, 1] coords."""
        if not np.any(active_mask):
            return None
        weights = combined * active_mask.astype(np.float32)
        total = float(np.sum(weights))
        if total <= 1e-8:
            return None
        h, w = combined.shape
        ys, xs = np.mgrid[0:h, 0:w]
        cx = float(np.sum(xs * weights) / total) / max(w - 1, 1)
        cy = float(np.sum(ys * weights) / total) / max(h - 1, 1)
        return (cx, cy)

    @staticmethod
    def _render_on_off_visualization(
        on_channel: np.ndarray,
        off_channel: np.ndarray,
        centroid: Optional[Tuple[float, float]],
    ) -> np.ndarray:
        """Render ON (cyan/blue) and OFF (orange/red) channels onto a dark charcoal canvas."""
        h, w = on_channel.shape
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:, :] = (18, 26, 20)  # Dark forest-charcoal BGR

        on_scaled = np.clip(on_channel * 4.5, 0.0, 1.0)
        off_scaled = np.clip(off_channel * 4.5, 0.0, 1.0)

        # BGR channels: ON -> Emerald-Mint (B=153, G=211, R=52), OFF -> Warm Amber-Coral (B=60, G=140, R=248)
        canvas[:, :, 0] = np.clip(
            canvas[:, :, 0] + on_scaled * 150 + off_scaled * 50, 0, 255
        ).astype(np.uint8)
        canvas[:, :, 1] = np.clip(
            canvas[:, :, 1] + on_scaled * 210 + off_scaled * 130, 0, 255
        ).astype(np.uint8)
        canvas[:, :, 2] = np.clip(
            canvas[:, :, 2] + on_scaled * 50 + off_scaled * 245, 0, 255
        ).astype(np.uint8)

        if centroid is not None:
            cx_px = int(np.clip(centroid[0] * (w - 1), 0, w - 1))
            cy_px = int(np.clip(centroid[1] * (h - 1), 0, h - 1))
            cv2.drawMarker(
                canvas,
                (cx_px, cy_px),
                (255, 255, 255),
                markerType=cv2.MARKER_CROSS,
                markerSize=8,
                thickness=1,
            )
        return canvas
