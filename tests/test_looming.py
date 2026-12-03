"""Unit tests for looming detection, TTC safeguards, and trajectory discrimination."""

from __future__ import annotations

import cv2
import numpy as np

from core.looming_detector import LoomingConfig, LoomingDetector


def _make_ring_activity(shape: tuple[int, int], center: tuple[int, int], radius: int) -> np.ndarray:
    canvas = np.zeros(shape, dtype=np.float32)
    cv2.circle(canvas, center, radius, 0.9, -1)
    return canvas


def test_looming_detector_positive_expansion_and_ttc() -> None:
    detector = LoomingDetector(LoomingConfig(history_window=5))
    est = None
    for r in (10, 14, 19, 25, 32, 40):
        act = _make_ring_activity((120, 160), (80, 60), r)
        est = detector.update(act, fps=25.0, whole_field_motion=False)

    assert est is not None
    assert est.is_approaching is True
    assert est.expansion_rate_rad_s > 0.05
    assert est.ttc_seconds is not None
    assert 0.05 <= est.ttc_seconds <= 25.0
    assert est.is_collision_course is True


def test_looming_detector_receding_safeguard() -> None:
    detector = LoomingDetector(LoomingConfig(history_window=5))
    est = None
    for r in (40, 33, 27, 21, 16, 11):
        act = _make_ring_activity((120, 160), (80, 60), r)
        est = detector.update(act, fps=25.0, whole_field_motion=False)

    assert est is not None
    assert est.is_approaching is False
    assert est.ttc_seconds is None


def test_looming_detector_off_axis_trajectory() -> None:
    detector = LoomingDetector(LoomingConfig(history_window=5, collision_corridor_radius=0.25))
    est_center = None
    for r in (8, 12, 17, 23, 30):
        est_center = detector.update(_make_ring_activity((120, 160), (80, 60), r), fps=25.0)

    detector.reset()
    est_corner = None
    for r in (8, 12, 17, 23, 30):
        est_corner = detector.update(_make_ring_activity((120, 160), (15, 15), r), fps=25.0)

    assert est_center is not None and est_corner is not None
    assert est_center.path_intersection_score > est_corner.path_intersection_score
    assert est_corner.is_collision_course is False
