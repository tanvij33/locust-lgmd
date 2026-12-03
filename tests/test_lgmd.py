"""Unit tests for preprocessing, excitation, FFI, lateral inhibition, and LGMD model."""

from __future__ import annotations

import cv2
import numpy as np

from core.feedforward_inhibition import FeedForwardInhibition
from core.lateral_inhibition import LateralInhibition
from core.lgmd_model import LGMDConfig, LGMDModel
from core.preprocessing import FramePreprocessor


def test_preprocessor_on_off_channels() -> None:
    prep = FramePreprocessor()
    f1 = np.full((120, 160, 3), 120, dtype=np.uint8)
    f2 = f1.copy()
    cv2.circle(f2, (80, 60), 20, (240, 240, 240), -1)  # Brightening -> ON
    cv2.circle(f2, (30, 30), 15, (20, 20, 20), -1)  # Darkening -> OFF

    out1 = prep.process(f1)
    assert out1.mean_activity == 0.0

    out2 = prep.process(f2)
    assert out2.on_channel.max() > 0.1
    assert out2.off_channel.max() > 0.1
    assert out2.visualization_bgr.shape == (120, 160, 3)


def test_ffi_suppresses_whole_field_motion() -> None:
    ffi = FeedForwardInhibition()
    # Whole-field uniform activity (e.g., camera pan)
    global_exc = np.full((120, 160), 0.25, dtype=np.float32)
    res = ffi.compute(global_exc)
    assert res.whole_field_motion_detected is True
    assert res.ffi_value > 0.5


def test_lateral_inhibition_suppresses_isolated_noise() -> None:
    lat = LateralInhibition()
    # Isolated single-pixel spikes
    noisy = np.zeros((60, 80), dtype=np.float32)
    noisy[10, 10] = 0.8
    noisy[40, 50] = 0.8
    res = lat.compute(noisy)
    assert res.suppressed_fraction > 0.5


def test_lgmd_responds_stronger_to_approaching_than_static() -> None:
    prep = FramePreprocessor()
    lgmd = LGMDModel(LGMDConfig())

    # Static frames -> ~0 activation
    static_frame = np.full((240, 320, 3), 200, dtype=np.uint8)
    for _ in range(5):
        p = prep.process(static_frame)
        out_static = lgmd.step(p.on_channel, p.off_channel)
    assert out_static.smoothed_activation < 0.05

    # Expanding dark circle -> strong LGMD activation
    prep.reset()
    lgmd.reset()
    peak_act = 0.0
    for r in range(8, 85, 6):
        frame = np.full((240, 320, 3), 210, dtype=np.uint8)
        cv2.circle(frame, (160, 120), r, (30, 30, 30), -1)
        p = prep.process(frame)
        out = lgmd.step(p.on_channel, p.off_channel)
        peak_act = max(peak_act, out.smoothed_activation)

    assert peak_act > 0.35
