"""Synthetic video scenario generator for offline LGMD testing and benchmarking.

Generates realistic perspective-projected 2D test videos using OpenCV along with
per-frame ground-truth labels (collision threat boolean, angular size, expansion rate,
and analytical time-to-contact) so the LGMD, looming, and decision engines can be
quantitatively evaluated without physical hardware or internet access.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class ScenarioSpec:
    """Metadata describing a synthetic test scenario."""

    scenario_id: str
    display_name: str
    description: str
    expected_threat: bool
    expected_behavior: str


SCENARIOS: Dict[str, ScenarioSpec] = {
    "approaching_object": ScenarioSpec(
        scenario_id="approaching_object",
        display_name="1. Approaching Object (Direct Looming)",
        description="A dark textured sphere approaches the virtual camera on a direct collision course.",
        expected_threat=True,
        expected_behavior="Accelerating angular expansion; LGMD activation & looming score rise sharply as TTC drops.",
    ),
    "receding_object": ScenarioSpec(
        scenario_id="receding_object",
        display_name="2. Receding Object",
        description="An object starts close to the camera and moves away, shrinking over time.",
        expected_threat=False,
        expected_behavior="Negative angular expansion; LGMD should not trigger sustained collision warnings.",
    ),
    "lateral_movement": ScenarioSpec(
        scenario_id="lateral_movement",
        display_name="3. Lateral Movement (Translational)",
        description="An object translates horizontally across the field of view at constant depth.",
        expected_threat=False,
        expected_behavior="Constant apparent size (theta_dot ~ 0); lateral inhibition & looming filter suppress false alarms.",
    ),
    "camera_movement": ScenarioSpec(
        scenario_id="camera_movement",
        display_name="4. Camera Movement (Whole-Field Ego-Motion)",
        description="The entire textured environment shifts horizontally to simulate camera panning/ego-motion.",
        expected_threat=False,
        expected_behavior="Widespread coherent motion activates feed-forward inhibition (FFI), suppressing LGMD output.",
    ),
    "cluttered_environment": ScenarioSpec(
        scenario_id="cluttered_environment",
        display_name="5. Cluttered Environment (Multi-Directional Distractors)",
        description="Multiple small objects and background textures move in different directions without looming.",
        expected_threat=False,
        expected_behavior="Lateral inhibition suppresses scattered local transients; no sustained collision threat.",
    ),
    "multiple_approaching_objects": ScenarioSpec(
        scenario_id="multiple_approaching_objects",
        display_name="6. Multiple Approaching Objects",
        description="Two objects expand simultaneously: one on a direct collision path and one off-axis.",
        expected_threat=True,
        expected_behavior="Strong LGMD excitation and looming detection with valid time-to-contact estimation.",
    ),
}


@dataclass
class FrameGroundTruth:
    """Analytical ground truth for a single synthetic frame."""

    frame_idx: int
    timestamp_s: float
    is_threat: bool
    true_theta_rad: float
    true_theta_dot: float
    true_ttc_s: Optional[float]


@dataclass
class GeneratedScenario:
    """Result of generating a synthetic scenario video."""

    scenario_id: str
    video_path: Path
    fps: float
    width: int
    height: int
    num_frames: int
    ground_truth: List[FrameGroundTruth]


def list_scenarios() -> List[ScenarioSpec]:
    """Return all supported synthetic scenario specifications."""
    return list(SCENARIOS.values())


def _create_textured_background(width: int, height: int, seed: int = 42) -> np.ndarray:
    """Create a subtle textured dark-gray background with grid lines for realistic motion cues."""
    rng = np.random.default_rng(seed)
    bg = np.full((height, width, 3), 210, dtype=np.uint8)
    noise = rng.integers(-8, 9, size=(height, width, 1), dtype=np.int16)
    bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Subtle grid lines so camera panning produces clear whole-field motion
    step = 40
    for x in range(0, width, step):
        cv2.line(bg, (x, 0), (x, height), (190, 190, 190), 1)
    for y in range(0, height, step):
        cv2.line(bg, (0, y), (width, y), (190, 190, 190), 1)
    return bg


def _draw_textured_circle(
    frame: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    base_color: Tuple[int, int, int] = (45, 45, 55),
) -> None:
    """Draw a high-contrast circular object with a subtle inner ring for realistic edges."""
    r = max(2, int(radius))
    cv2.circle(frame, center, r, base_color, -1, lineType=cv2.LINE_AA)
    if r > 6:
        inner_color = (
            min(255, base_color[0] + 35),
            min(255, base_color[1] + 35),
            min(255, base_color[2] + 35),
        )
        cv2.circle(frame, center, max(2, int(r * 0.65)), inner_color, 2, lineType=cv2.LINE_AA)


def generate_scenario_video(
    scenario_id: str,
    output_dir: Optional[Path] = None,
    width: int = 320,
    height: int = 240,
    fps: float = 30.0,
    duration_s: float = 4.0,
    filename: Optional[str] = None,
) -> GeneratedScenario:
    """Generate a synthetic scenario video and analytical ground truth.

    Args:
        scenario_id: One of the keys in SCENARIOS.
        output_dir: Directory where the video will be saved (defaults to data/generated).
        width: Video frame width in pixels.
        height: Video frame height in pixels.
        fps: Frames per second.
        duration_s: Total video duration in seconds.
        filename: Optional custom output filename.

    Returns:
        GeneratedScenario with video path and per-frame ground truth.
    """
    if scenario_id not in SCENARIOS:
        raise ValueError(f"Unknown scenario_id '{scenario_id}'. Valid options: {list(SCENARIOS)}")

    if output_dir is None:
        output_dir = Path(__file__).resolve().parent.parent / "data" / "generated"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    out_name = filename or f"{scenario_id}.mp4"
    video_path = output_dir / out_name

    num_frames = max(15, int(round(fps * duration_s)))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        # Fallback to AVI/MJPG if mp4v codec is unavailable
        video_path = output_dir / f"{Path(out_name).stem}.avi"
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open OpenCV VideoWriter for {video_path}")

    base_bg = _create_textured_background(width, height)
    focal_px = float(width) * 0.9
    obj_half_size_m = 0.5  # Virtual object radius = 0.5 m
    ground_truth: List[FrameGroundTruth] = []
    rng = np.random.default_rng(123)

    # Pre-generate distractor trajectories for cluttered_environment
    num_distractors = 14
    distractor_pos = np.column_stack(
        [
            rng.uniform(20, width - 20, size=num_distractors),
            rng.uniform(20, height - 20, size=num_distractors),
        ]
    )
    angles = rng.uniform(0, 2 * np.pi, size=num_distractors)
    speeds = rng.uniform(1.5, 4.5, size=num_distractors)
    distractor_vel = np.column_stack([np.cos(angles) * speeds, np.sin(angles) * speeds])
    distractor_radii = rng.integers(5, 13, size=num_distractors)

    for i in range(num_frames):
        t = i / fps
        progress = i / max(num_frames - 1, 1)
        frame = base_bg.copy()

        is_threat = False
        theta_rad = 0.0
        theta_dot = 0.0
        ttc_s: Optional[float] = None

        if scenario_id == "approaching_object":
            # Distance shrinks linearly from 12.0 m to 1.1 m over duration
            z0, v = 12.0, 10.9 / max(duration_s, 0.1)
            z = max(1.0, z0 - v * t)
            radius_px = int(np.clip((focal_px * obj_half_size_m) / z, 4, min(width, height) * 0.48))
            _draw_textured_circle(frame, (width // 2, height // 2), radius_px, (35, 35, 50))

            theta_rad = 2.0 * np.arctan2(obj_half_size_m, z)
            # d(theta)/dt = (2 * R * v) / (z^2 + R^2)
            theta_dot = float((2.0 * obj_half_size_m * v) / (z * z + obj_half_size_m * obj_half_size_m))
            ttc_s = float(z / v)
            # Threat active once object begins noticeable approach (after initial static frames)
            is_threat = i >= 3

        elif scenario_id == "receding_object":
            z0, v = 1.6, 9.0 / max(duration_s, 0.1)
            z = z0 + v * t
            radius_px = int(np.clip((focal_px * obj_half_size_m) / z, 4, min(width, height) * 0.45))
            _draw_textured_circle(frame, (width // 2, height // 2), radius_px, (45, 45, 60))

            theta_rad = 2.0 * np.arctan2(obj_half_size_m, z)
            theta_dot = float(-(2.0 * obj_half_size_m * v) / (z * z + obj_half_size_m * obj_half_size_m))
            ttc_s = None
            is_threat = False

        elif scenario_id == "lateral_movement":
            radius_px = 26
            cx = int(20 + (width - 40) * progress)
            cy = height // 2
            _draw_textured_circle(frame, (cx, cy), radius_px, (40, 40, 55))

            theta_rad = float(2.0 * np.arctan2(radius_px, focal_px))
            theta_dot = 0.0
            ttc_s = None
            is_threat = False

        elif scenario_id == "camera_movement":
            # Whole-field horizontal panning using np.roll (periodic grid shift)
            shift_x = int(i * 4)
            frame = np.roll(base_bg, shift=shift_x, axis=1)
            # Add static pillars in the world that pan together with background
            for px_world in (70, 170, 260):
                px = (px_world + shift_x) % width
                cv2.rectangle(frame, (px - 10, 40), (px + 10, height - 40), (70, 70, 80), -1)
            theta_rad = 0.0
            theta_dot = 0.0
            ttc_s = None
            is_threat = False

        elif scenario_id == "cluttered_environment":
            # Subtle background sway + multiple small non-looming moving objects
            shift_x = int(round(8.0 * np.sin(2.0 * np.pi * t * 0.6)))
            frame = np.roll(base_bg, shift=shift_x, axis=1)
            for idx in range(num_distractors):
                distractor_pos[idx] += distractor_vel[idx]
                # Bounce inside frame
                for dim, limit in ((0, width - 15), (1, height - 15)):
                    if distractor_pos[idx, dim] < 15 or distractor_pos[idx, dim] > limit:
                        distractor_vel[idx, dim] *= -1
                        distractor_pos[idx, dim] = np.clip(distractor_pos[idx, dim], 15, limit)
                cx, cy = int(distractor_pos[idx, 0]), int(distractor_pos[idx, 1])
                _draw_textured_circle(frame, (cx, cy), int(distractor_radii[idx]), (55, 55, 65))
            theta_rad = 0.0
            theta_dot = 0.0
            ttc_s = None
            is_threat = False

        elif scenario_id == "multiple_approaching_objects":
            # Primary centered approaching object
            z1_0, v1 = 11.0, 9.8 / max(duration_s, 0.1)
            z1 = max(1.0, z1_0 - v1 * t)
            r1 = int(np.clip((focal_px * obj_half_size_m) / z1, 4, min(width, height) * 0.42))
            _draw_textured_circle(frame, (int(width * 0.48), int(height * 0.50)), r1, (30, 30, 45))

            # Secondary off-axis approaching object (starts slightly later/further)
            z2_0, v2 = 13.5, 11.0 / max(duration_s, 0.1)
            z2 = max(1.3, z2_0 - v2 * t)
            r2 = int(np.clip((focal_px * 0.4 / z2), 3, min(width, height) * 0.30))
            _draw_textured_circle(frame, (int(width * 0.78), int(height * 0.34)), r2, (60, 40, 40))

            theta_rad = 2.0 * np.arctan2(obj_half_size_m, z1)
            theta_dot = float((2.0 * obj_half_size_m * v1) / (z1 * z1 + obj_half_size_m * obj_half_size_m))
            ttc_s = float(z1 / v1)
            is_threat = i >= 3

        writer.write(frame)
        ground_truth.append(
            FrameGroundTruth(
                frame_idx=i,
                timestamp_s=float(t),
                is_threat=is_threat,
                true_theta_rad=float(theta_rad),
                true_theta_dot=float(theta_dot),
                true_ttc_s=ttc_s,
            )
        )

    writer.release()

    return GeneratedScenario(
        scenario_id=scenario_id,
        video_path=video_path,
        fps=fps,
        width=width,
        height=height,
        num_frames=num_frames,
        ground_truth=ground_truth,
    )
