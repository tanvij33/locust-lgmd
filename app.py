"""LOCUST LGMD: Bio-inspired Visual Collision Detection and Avoidance System.

Main Streamlit interactive telemetry and research dashboard.
"""

from __future__ import annotations

import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from core.decision_engine import CollisionDecision, CollisionDecisionEngine, DecisionThresholds, ThreatLevel
from core.excitation import ExcitationConfig
from core.feedforward_inhibition import FFIConfig
from core.lateral_inhibition import LateralInhibitionConfig
from core.lgmd_model import LGMDConfig, LGMDModel, LGMDOutput
from core.looming_detector import LoomingConfig, LoomingDetector, LoomingEstimate
from core.preprocessing import FramePreprocessor, PreprocessedFrame, PreprocessingConfig
from dashboard.components import (
    inject_custom_css,
    render_about_section,
    render_metric_card,
    render_threat_banner,
)
from dashboard.visualizations import (
    THREAT_COLORS,
    plot_activation_timeline,
    plot_algorithm_comparison,
    plot_latency_timeline,
    plot_ttc_timeline,
    render_annotated_original,
    render_heatmap_rgb,
)
from evaluation.benchmark import run_benchmark_suite
from evaluation.latency import ResourceMonitor
from evaluation.metrics import compute_classification_metrics
from simulation.generate_scenarios import SCENARIOS, generate_scenario_video, list_scenarios
from simulation.test_scenarios import run_scenario_pipeline

st.set_page_config(
    page_title="LOCUST LGMD | Bio-Inspired Collision Detection",
    page_icon="🦗",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


def _init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "video_path": None,
        "video_source_label": "None",
        "video_meta": None,
        "is_playing": False,
        "frame_idx": 0,
        "history_rows": [],
        "live_trace": [],
        "latest_prep": None,
        "latest_lgmd": None,
        "latest_looming": None,
        "latest_decision": None,
        "latest_orig_bgr": None,
        "sim_result": None,
        "benchmark_results": None,
        "preprocessor": FramePreprocessor(PreprocessingConfig()),
        "lgmd_model": LGMDModel(LGMDConfig()),
        "looming_detector": LoomingDetector(LoomingConfig()),
        "decision_engine": CollisionDecisionEngine(DecisionThresholds()),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_pipeline_state(lgmd_cfg: LGMDConfig, thresholds: DecisionThresholds) -> None:
    st.session_state.frame_idx = 0
    st.session_state.is_playing = False
    st.session_state.live_trace = []
    st.session_state.latest_prep = None
    st.session_state.latest_lgmd = None
    st.session_state.latest_looming = None
    st.session_state.latest_decision = None
    st.session_state.latest_orig_bgr = None
    st.session_state.preprocessor = FramePreprocessor(PreprocessingConfig())
    st.session_state.lgmd_model = LGMDModel(lgmd_cfg)
    st.session_state.looming_detector = LoomingDetector(LoomingConfig())
    st.session_state.decision_engine = CollisionDecisionEngine(thresholds)


def _probe_video(path: str) -> Optional[Dict[str, Any]]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return {"width": w, "height": h, "fps": fps if fps > 1.0 else 25.0, "total_frames": total}


def _process_single_frame(
    frame_bgr: np.ndarray, fps: float, source_label: str
) -> tuple[PreprocessedFrame, LGMDOutput, LoomingEstimate, CollisionDecision, float]:
    t0 = time.perf_counter()
    prep: PreprocessedFrame = st.session_state.preprocessor.process(frame_bgr)
    lgmd_out: LGMDOutput = st.session_state.lgmd_model.step(prep.on_channel, prep.off_channel)
    looming_out: LoomingEstimate = st.session_state.looming_detector.update(
        lgmd_out.post_inhibition_map,
        fps=fps,
        whole_field_motion=lgmd_out.whole_field_motion_detected,
    )
    decision: CollisionDecision = st.session_state.decision_engine.evaluate(lgmd_out, looming_out)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    st.session_state.latest_prep = prep
    st.session_state.latest_lgmd = lgmd_out
    st.session_state.latest_looming = looming_out
    st.session_state.latest_decision = decision
    st.session_state.latest_orig_bgr = frame_bgr

    idx = st.session_state.frame_idx
    timestamp_s = idx / max(fps, 1.0)
    row = {
        "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
        "frame_idx": idx,
        "timestamp_s": round(timestamp_s, 3),
        "scenario": source_label,
        "threat_level": decision.threat_level.value,
        "lgmd_activation": round(lgmd_out.smoothed_activation, 4),
        "mean_excitation": round(lgmd_out.mean_excitation, 4),
        "ffi_value": round(lgmd_out.ffi_value, 4),
        "expansion_rate_rad_s": round(looming_out.expansion_rate_rad_s, 4),
        "ttc_seconds": round(looming_out.ttc_seconds, 3) if looming_out.ttc_seconds is not None else None,
        "looming_confidence": round(looming_out.looming_confidence, 4),
        "frame_latency_ms": round(latency_ms, 3),
        "reason": decision.reason,
    }
    st.session_state.live_trace.append(row)
    st.session_state.history_rows.append(row)
    if len(st.session_state.history_rows) > 2000:
        st.session_state.history_rows = st.session_state.history_rows[-2000:]

    return prep, lgmd_out, looming_out, decision, latency_ms


_init_session_state()

# ---------------------------------------------------------------------------
# Sidebar: Biological Model Parameters & Thresholds
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🦗 LOCUST LGMD")
    st.caption("Bio-Inspired Visual Collision Detection")
    st.divider()

    st.subheader("LGMD Neural Parameters")
    enable_ffi = st.toggle(
        "Enable Feed-Forward Inhibition (FFI)",
        value=True,
        help="Global inhibition across the whole visual field to veto camera panning and ego-motion.",
    )
    enable_lat = st.toggle(
        "Enable Lateral Inhibition",
        value=True,
        help="Delayed surround inhibition that suppresses scattered clutter and non-expanding lateral motion.",
    )
    ffi_gain = st.slider(
        "FFI Gain",
        0.5,
        5.0,
        2.2,
        0.1,
        help="Strength of whole-field motion suppression. Higher values reject camera movement more aggressively.",
    )
    lat_weight = st.slider(
        "Lateral Inhibition Weight",
        0.1,
        1.5,
        0.85,
        0.05,
        help="Strength of delayed surround inhibition subtracted from local excitation.",
    )
    smoothing_alpha = st.slider(
        "Temporal Smoothing (α)",
        0.1,
        0.9,
        0.45,
        0.05,
        help="EMA smoothing across consecutive frames. Higher α reacts faster; lower α reduces noise.",
    )

    st.subheader("Decision Thresholds")
    critical_ttc = st.slider(
        "Critical TTC (s)",
        0.5,
        3.0,
        1.6,
        0.1,
        help="Estimated Time-to-Contact (τ) threshold below which an intersecting threat triggers CRITICAL.",
    )
    warning_ttc = st.slider(
        "Warning TTC (s)",
        1.5,
        6.0,
        3.2,
        0.1,
        help="Estimated Time-to-Contact (τ) threshold below which an approaching object triggers WARNING.",
    )
    critical_lgmd = st.slider(
        "Critical LGMD Activation",
        0.4,
        0.95,
        0.65,
        0.05,
        help="Minimum smoothed LGMD activation [0–1] required alongside Critical TTC for a CRITICAL alert.",
    )

    with st.expander("ℹ️ Parameter Guide"):
        st.markdown(
            """
            - **FFI & FFI Gain:** Vetoes global scene shifts (camera pan/ego-motion).
            - **Lateral Inhibition & Weight:** Filters scattered clutter & lateral translation.
            - **Temporal Smoothing (α):** Balances reaction speed vs. stability.
            - **Critical / Warning TTC:** Time-to-contact cutoffs (in seconds) for risk alerts.
            - **Critical LGMD Activation:** Neural firing threshold for immediate collision warning.
            """
        )

    current_lgmd_cfg = LGMDConfig(
        excitation=ExcitationConfig(),
        ffi=FFIConfig(gain=ffi_gain),
        lateral=LateralInhibitionConfig(inhibition_weight=lat_weight),
        enable_ffi=enable_ffi,
        enable_lateral_inhibition=enable_lat,
        temporal_smoothing_alpha=smoothing_alpha,
    )
    current_thresholds = DecisionThresholds(
        critical_ttc_s=critical_ttc,
        warning_ttc_s=warning_ttc,
        critical_lgmd=critical_lgmd,
    )
    # Apply live parameter updates to active engine instances
    st.session_state.lgmd_model.config = current_lgmd_cfg
    st.session_state.lgmd_model.ffi_layer.config.gain = ffi_gain
    st.session_state.lgmd_model.lateral_layer.config.inhibition_weight = lat_weight
    st.session_state.decision_engine.thresholds = current_thresholds

    st.divider()
    st.caption("Software-Only Simulation • OpenCV + NumPy + SciPy")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div style="display:flex; justify-content:space-between; align-items:flex-end; margin-bottom:0.5rem;">
        <div>
            <h1 style="margin:0;">LOCUST LGMD</h1>
            <p style="margin:0; color:#38BDF8; font-size:0.95rem;">
                Bio-inspired Visual Collision Detection &amp; Time-to-Contact Telemetry
            </p>
        </div>
        <div style="text-align:right; color:#94A3B8; font-size:0.82rem;">
            Research Question: <em>Can bio-inspired looming math detect collisions without heavy object-recognition DL?</em>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tabs = st.tabs(
    [
        "1. Overview",
        "2. Live Detection",
        "3. Biological Model",
        "4. Performance Analytics",
        "5. Simulation Lab",
        "6. Detection History",
        "7. About & Industry",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: OVERVIEW
# ---------------------------------------------------------------------------
with tabs[0]:
    latest_dec: Optional[CollisionDecision] = st.session_state.latest_decision
    latest_lgmd: Optional[LGMDOutput] = st.session_state.latest_lgmd
    meta = st.session_state.video_meta

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("System Status", "ONLINE", "#10B981")
    with c2:
        src_txt = st.session_state.video_source_label if meta else "No Video Loaded"
        render_metric_card("Video Input", src_txt[:22], "#38BDF8")
    with c3:
        state_val = latest_dec.threat_level.value if latest_dec else "SAFE"
        render_metric_card("Collision-Risk State", state_val, THREAT_COLORS.get(state_val, "#10B981"))
    with c4:
        act_val = f"{latest_lgmd.smoothed_activation:.3f}" if latest_lgmd else "0.000"
        render_metric_card("Latest LGMD Activation", act_val, "#00E5FF")

    if latest_dec:
        render_threat_banner(latest_dec)

    st.markdown(
        """
        ### System Overview
        **LOCUST LGMD** implements a simplified computational model of the locust **Lobula Giant Movement
        Detector (LGMD)** neuron to detect impending collisions directly from visual expansion (*looming*)
        without relying on deep-learning object classification.

        - **Quick Start:** Go to **Live Detection** to upload an MP4/AVI/MOV video, capture from webcam,
          or load a synthetic approaching-object video with one click.
        - **Scientific Validation:** Use **Simulation Lab** and **Performance Analytics** to run
          ground-truth benchmarks comparing Frame-Difference, LGMD without inhibition, and Complete LGMD.
        """
    )

    with st.expander("📖 Key Terms & Telemetry Glossary", expanded=True):
        g1, g2 = st.columns(2)
        with g1:
            st.markdown(
                """
                - **LGMD (Lobula Giant Movement Detector):** A wide-field visual neuron in locusts that
                  responds selectively to *looming* (approaching) objects.
                - **DCMD (Descending Contralateral Movement Detector):** Postsynaptic partner neuron
                  that relays LGMD spikes to motor circuits to trigger escape/avoidance.
                - **ON / OFF Channels:** Half-wave rectified temporal luminance changes — **ON** captures
                  brightening edges, **OFF** captures darkening edges.
                - **Excitation (P-layer):** Retinotopic summation of ON and OFF visual activity.
                - **Lateral Inhibition (S-layer):** Delayed surround inhibition that suppresses scattered
                  clutter and constant-size lateral movement.
                - **Feed-Forward Inhibition (FFI):** Global inhibition triggered by widespread coherent
                  motion (e.g., camera panning) to prevent false alarms.
                """
            )
        with g2:
            st.markdown(
                """
                - **Looming (θ & θ̇):** Apparent angular size $\\theta$ (radians) and its rate of
                  expansion $\\dot{\\theta} = d\\theta/dt$ (rad/s). Positive $\\dot{\\theta}$ indicates approach.
                - **Time-to-Contact (TTC / τ):** Estimated seconds until contact, $\\tau = \\theta / \\dot{\\theta}$
                  (undefined when $\\dot{\\theta} \\le 0$).
                - **Risk States:**
                  - `SAFE`: Low activation or FFI-vetoed ego-motion.
                  - `MONITOR`: Moderate activity or off-axis expansion.
                  - `WARNING`: Sustained looming with TTC below Warning threshold.
                  - `CRITICAL`: High LGMD activation + short TTC on an intersecting collision path.
                - **Benchmark Metrics:** **Precision** (true threats among alerts), **Recall** (detected
                  threats), **FPR** (false alarm rate), **FNR** (missed threat rate).
                """
            )

        st.divider()
        st.markdown("#### Sidebar Controls & Decision Thresholds")
        p1, p2 = st.columns(2)
        with p1:
            st.markdown(
                """
                - **Enable Feed-Forward Inhibition (FFI)** *(Default: On)*: Enables global whole-field
                  inhibition to veto camera panning and ego-motion.
                - **Enable Lateral Inhibition** *(Default: On)*: Enables delayed 2D surround inhibition
                  and 3×3 spatial grouping to filter clutter and lateral movement.
                - **FFI Gain** *(Range: 0.50–5.00, Default: 2.20)*: Multiplier on global FFI strength.
                  Higher values suppress camera movement more strongly; lower values increase sensitivity.
                - **Lateral Inhibition Weight** *(Range: 0.10–1.50, Default: 0.85)*: Weight of delayed
                  surround inhibition subtracted from local excitation. Higher values sharpen edge selectivity.
                """
            )
        with p2:
            st.markdown(
                """
                - **Temporal Smoothing (α)** *(Range: 0.10–0.90, Default: 0.45)*: Exponential moving
                  average factor across frames. Higher α reacts faster; lower α smooths out frame noise.
                - **Critical TTC (s)** *(Range: 0.50–3.00 s, Default: 1.60 s)*: Time-to-Contact cutoff
                  below which an intersecting approaching object triggers **CRITICAL**.
                - **Warning TTC (s)** *(Range: 1.50–6.00 s, Default: 3.20 s)*: Time-to-Contact cutoff
                  below which an approaching object triggers **WARNING**.
                - **Critical LGMD Activation** *(Range: 0.40–0.95, Default: 0.65)*: Minimum smoothed
                  LGMD score required alongside Critical TTC to trigger a **CRITICAL** alert.
                """
            )

# ---------------------------------------------------------------------------
# TAB 2: LIVE DETECTION
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Video Input & Frame-by-Frame Looming Detection")

    in_col1, in_col2, in_col3 = st.columns([2, 1.3, 1.2])
    with in_col1:
        uploaded = st.file_uploader(
            "Upload Video (MP4, AVI, MOV)", type=["mp4", "avi", "mov"], key="video_uploader"
        )
        if uploaded is not None:
            file_sig = f"{uploaded.name}_{uploaded.size}"
            if st.session_state.get("_loaded_upload_sig") != file_sig:
                suffix = Path(uploaded.name).suffix or ".mp4"
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                tmp.write(uploaded.read())
                tmp.close()
                probe = _probe_video(tmp.name)
                if probe is None:
                    st.error("Invalid or unreadable video file.")
                else:
                    st.session_state.video_path = tmp.name
                    st.session_state.video_source_label = uploaded.name
                    st.session_state.video_meta = probe
                    st.session_state._loaded_upload_sig = file_sig
                    _reset_pipeline_state(current_lgmd_cfg, current_thresholds)

    with in_col2:
        quick_scen = st.selectbox(
            "Or Load Synthetic Scenario",
            options=list(SCENARIOS.keys()),
            format_func=lambda k: SCENARIOS[k].display_name,
        )
        if st.button("Generate & Load Scenario", use_container_width=True):
            gen = generate_scenario_video(quick_scen, duration_s=3.5, fps=25.0)
            st.session_state.video_path = str(gen.video_path)
            st.session_state.video_source_label = f"Synthetic: {quick_scen}"
            st.session_state.video_meta = _probe_video(str(gen.video_path))
            _reset_pipeline_state(current_lgmd_cfg, current_thresholds)
            st.rerun()

    with in_col3:
        st.markdown("**Optional Webcam Snapshot / Feed**")
        cam_img = st.camera_input("Capture Webcam Frame", label_visibility="collapsed")
        if cam_img is not None:
            file_bytes = np.asarray(bytearray(cam_img.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if frame is not None:
                _process_single_frame(frame, fps=15.0, source_label="Webcam Snapshot")

    meta = st.session_state.video_meta
    vpath = st.session_state.video_path

    if vpath and meta:
        info_c1, info_c2, info_c3, info_c4 = st.columns(4)
        info_c1.metric("Resolution", f"{meta['width']} × {meta['height']}")
        info_c2.metric("Source FPS", f"{meta['fps']:.1f}")
        info_c3.metric("Total Frames", f"{meta['total_frames']}")
        info_c4.metric("Current Frame", f"{st.session_state.frame_idx}")

        ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns(5)
        if ctrl1.button("▶ Play", use_container_width=True):
            st.session_state.is_playing = True
        if ctrl2.button("⏸ Pause", use_container_width=True):
            st.session_state.is_playing = False
        if ctrl3.button("⏭ Step +1", use_container_width=True):
            st.session_state.is_playing = False
            cap = cv2.VideoCapture(vpath)
            cap.set(cv2.CAP_PROP_POS_FRAMES, st.session_state.frame_idx)
            ret, frame = cap.read()
            cap.release()
            if ret:
                _process_single_frame(frame, meta["fps"], st.session_state.video_source_label)
                st.session_state.frame_idx += 1
        if ctrl4.button("🔄 Reset", use_container_width=True):
            _reset_pipeline_state(current_lgmd_cfg, current_thresholds)
            st.rerun()
        if ctrl5.button("⚡ Run Full Video", use_container_width=True):
            _reset_pipeline_state(current_lgmd_cfg, current_thresholds)
            cap = cv2.VideoCapture(vpath)
            prog = st.progress(0.0, text="Processing frames...")
            total = max(meta["total_frames"], 1)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                _process_single_frame(frame, meta["fps"], st.session_state.video_source_label)
                st.session_state.frame_idx += 1
                prog.progress(min(1.0, st.session_state.frame_idx / total))
            cap.release()
            prog.empty()
            st.session_state.is_playing = False

        # Playback loop: process a few frames per rerun for smooth live update
        if st.session_state.is_playing:
            cap = cv2.VideoCapture(vpath)
            cap.set(cv2.CAP_PROP_POS_FRAMES, st.session_state.frame_idx)
            ret, frame = cap.read()
            cap.release()
            if ret:
                _process_single_frame(frame, meta["fps"], st.session_state.video_source_label)
                st.session_state.frame_idx += 1
            else:
                st.session_state.is_playing = False

        # Display Side-by-Side Video & Telemetry
        if st.session_state.latest_orig_bgr is not None:
            prep: PreprocessedFrame = st.session_state.latest_prep
            lgmd_out: LGMDOutput = st.session_state.latest_lgmd
            loom: LoomingEstimate = st.session_state.latest_looming
            dec: CollisionDecision = st.session_state.latest_decision

            render_threat_banner(dec)

            vcol1, vcol2 = st.columns(2)
            with vcol1:
                st.markdown("**Original Video + Looming & Corridor Overlay**")
                annot_bgr = render_annotated_original(
                    st.session_state.latest_orig_bgr, loom, dec.threat_level
                )
                st.image(cv2.cvtColor(annot_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
            with vcol2:
                st.markdown("**Processed ON/OFF Visual Activity (Cyan=ON, Orange=OFF)**")
                st.image(
                    cv2.cvtColor(prep.visualization_bgr, cv2.COLOR_BGR2RGB),
                    use_container_width=True,
                )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("LGMD Activation", f"{lgmd_out.smoothed_activation:.3f}")
            m2.metric("Expansion Rate (θ̇)", f"{loom.expansion_rate_rad_s:.3f} rad/s")
            ttc_disp = f"{loom.ttc_seconds:.2f} s" if loom.ttc_seconds is not None else "N/A"
            m3.metric("Estimated TTC (τ)", ttc_disp)
            m4.metric("Looming Confidence", f"{loom.looming_confidence:.2f}")

            if st.session_state.is_playing:
                time.sleep(0.03)
                st.rerun()
    else:
        st.info("Upload a video file or generate a synthetic scenario above to begin live detection.")

# ---------------------------------------------------------------------------
# TAB 3: BIOLOGICAL MODEL
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("LGMD & DCMD Neural Architecture Visualization")
    st.markdown(
        """
        - **Excitation (P-Layer):** Retinotopic summation of half-wave rectified ON & OFF luminance changes.
        - **Lateral Inhibition (S-Layer):** Delayed 2D surround inhibition suppresses scattered clutter and slow translation.
        - **Feed-Forward Inhibition (FFI):** Global activity summation vetoes whole-field camera movement.
        - **LGMD → DCMD Output:** Nonlinear sigmoid integration over consecutive frames drives escape/avoidance triggers.
        """
    )

    if st.session_state.latest_lgmd is not None:
        lgmd_out = st.session_state.latest_lgmd
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Mean Excitation", f"{lgmd_out.mean_excitation:.4f}")
        b2.metric("Feed-Forward Inhibition", f"{lgmd_out.ffi_value:.4f}")
        b3.metric("Mean Lateral Inhibition", f"{lgmd_out.mean_lateral_inhibition:.4f}")
        b4.metric("Smoothed LGMD Output", f"{lgmd_out.smoothed_activation:.4f}")

        h1, h2, h3 = st.columns(3)
        with h1:
            st.markdown("**1. Excitation Map**")
            st.image(render_heatmap_rgb(lgmd_out.excitation_map, cv2.COLORMAP_OCEAN), use_container_width=True)
        with h2:
            st.markdown("**2. Lateral Inhibition Map**")
            st.image(render_heatmap_rgb(lgmd_out.lateral_inhibition_map, cv2.COLORMAP_PLASMA), use_container_width=True)
        with h3:
            st.markdown("**3. Post-Inhibition LGMD Field**")
            st.image(render_heatmap_rgb(lgmd_out.post_inhibition_map, cv2.COLORMAP_INFERNO), use_container_width=True)
    else:
        st.info("Process at least one frame in **Live Detection** to inspect live neural layer maps.")

# ---------------------------------------------------------------------------
# TAB 4: PERFORMANCE ANALYTICS
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Real-Time Telemetry & Algorithm Benchmarking")

    trace_df = pd.DataFrame(st.session_state.live_trace)
    if not trace_df.empty:
        p1, p2 = st.columns(2)
        with p1:
            st.plotly_chart(plot_activation_timeline(trace_df), use_container_width=True)
        with p2:
            st.plotly_chart(plot_ttc_timeline(trace_df), use_container_width=True)

        p3, p4 = st.columns([2, 1])
        with p3:
            st.plotly_chart(plot_latency_timeline(trace_df), use_container_width=True)
        with p4:
            mean_lat = float(trace_df["frame_latency_ms"].mean())
            fps_est = 1000.0 / max(mean_lat, 1e-4)
            snap = ResourceMonitor()
            snap.start()
            res_now = snap.stop()
            st.metric("Mean Frame Latency", f"{mean_lat:.2f} ms")
            st.metric("Achieved Throughput", f"{fps_est:.1f} FPS")
            st.metric("Process Memory (RSS)", f"{res_now.memory_mb:.1f} MB")
    else:
        st.info("Run a video in **Live Detection** to populate per-frame activation and TTC graphs.")

    st.divider()
    st.subheader("Comparative Algorithm Benchmark (Measured on Synthetic Ground Truth)")
    st.caption(
        "Compares (A) Basic Frame-Difference, (B) LGMD without Inhibition, and (C) Complete LGMD "
        "with Feed-Forward & Lateral Inhibition across all 6 synthetic scenarios."
    )
    if st.button("🚀 Run Full 6-Scenario Benchmark", type="primary"):
        with st.spinner("Generating synthetic scenarios and benchmarking all 3 configurations..."):
            st.session_state.benchmark_results = run_benchmark_suite(duration_s=2.5, fps=25.0)

    if st.session_state.benchmark_results is not None:
        bench = st.session_state.benchmark_results
        st.plotly_chart(plot_algorithm_comparison(bench.summary_df), use_container_width=True)
        st.markdown("**Overall Measured Summary**")
        st.dataframe(bench.summary_df, use_container_width=True, hide_index=True)
        with st.expander("Per-Scenario Breakdown"):
            st.dataframe(bench.per_scenario_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# TAB 5: SIMULATION LAB
# ---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Synthetic Scenario Simulation Lab")
    specs = list_scenarios()
    selected_sid = st.selectbox(
        "Select Synthetic Scenario",
        options=[s.scenario_id for s in specs],
        format_func=lambda sid: SCENARIOS[sid].display_name,
        key="sim_lab_selector",
    )
    spec = SCENARIOS[selected_sid]
    st.markdown(f"**Description:** {spec.description}")
    st.markdown(f"**Expected Ground-Truth Threat:** `{spec.expected_threat}` — {spec.expected_behavior}")

    sc1, sc2 = st.columns(2)
    sim_duration = sc1.slider("Scenario Duration (s)", 2.0, 6.0, 3.0, 0.5)
    sim_fps = sc2.slider("Simulation FPS", 15.0, 30.0, 25.0, 5.0)

    if st.button("▶ Generate & Execute Scenario Test", type="primary"):
        with st.spinner(f"Running {spec.display_name}..."):
            res = run_scenario_pipeline(
                scenario_id=selected_sid,
                detector_mode="lgmd_full",
                lgmd_config=current_lgmd_cfg,
                thresholds=current_thresholds,
                duration_s=sim_duration,
                fps=sim_fps,
            )
            st.session_state.sim_result = res

    if st.session_state.sim_result is not None:
        res = st.session_state.sim_result
        sdf = res.records_df
        m = compute_classification_metrics(sdf["gt_threat"], sdf["pred_threat"])

        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("Accuracy", f"{m.accuracy:.3f}")
        r2.metric("Precision", f"{m.precision:.3f}")
        r3.metric("Recall", f"{m.recall:.3f}")
        r4.metric("FPR", f"{m.false_positive_rate:.3f}")
        r5.metric("Throughput", f"{res.achieved_fps:.1f} FPS")

        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(plot_activation_timeline(sdf), use_container_width=True)
        with g2:
            st.plotly_chart(plot_ttc_timeline(sdf), use_container_width=True)

        st.caption(f"Generated test video saved at: `{res.scenario.video_path}`")

# ---------------------------------------------------------------------------
# TAB 6: DETECTION HISTORY
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Detection History & CSV Export")
    hist_df = pd.DataFrame(st.session_state.history_rows)
    if not hist_df.empty:
        col_f1, col_f2 = st.columns([3, 1])
        with col_f1:
            filter_levels = st.multiselect(
                "Filter by Threat Level",
                options=[t.value for t in ThreatLevel],
                default=[t.value for t in ThreatLevel],
            )
        filtered = hist_df[hist_df["threat_level"].isin(filter_levels)]
        with col_f2:
            csv_bytes = filtered.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇ Export CSV",
                data=csv_bytes,
                file_name="locust_lgmd_detection_history.csv",
                mime="text/csv",
                use_container_width=True,
            )
        st.dataframe(filtered, use_container_width=True, hide_index=True)
    else:
        st.info("No detection records logged yet. Process a video in **Live Detection**.")

# ---------------------------------------------------------------------------
# TAB 7: ABOUT & INDUSTRY
# ---------------------------------------------------------------------------
with tabs[6]:
    render_about_section()
