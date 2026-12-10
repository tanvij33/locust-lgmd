"""Reusable Streamlit UI components and nature-inspired bio-vision styling."""

from __future__ import annotations

import streamlit as st

from core.decision_engine import CollisionDecision
from dashboard.visualizations import THREAT_COLORS


def inject_custom_css() -> None:
    """Inject a sleek botanical/locust-inspired dark-canopy theme."""
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top right, #0E1F17 0%, #08100C 60%);
            color: #E2ECE6;
        }
        [data-testid="stSidebar"] {
            background-color: #0B1611;
            border-right: 1px solid #1E3529;
        }
        h1, h2, h3 {
            color: #ECFDF5;
            letter-spacing: -0.015em;
        }
        .bio-hero {
            background: linear-gradient(135deg, #10241A 0%, #0B1711 100%);
            border: 1px solid #1E3A2B;
            border-left: 5px solid #34D399;
            border-radius: 12px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1rem;
        }
        .aero-card {
            background: linear-gradient(145deg, #101F17, #0D1812);
            border: 1px solid #1F382B;
            border-radius: 12px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.75rem;
        }
        .aero-card-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #8FB39E;
            margin-bottom: 0.25rem;
        }
        .aero-card-value {
            font-size: 1.5rem;
            font-weight: 700;
            color: #34D399;
        }
        .step-card {
            background: #0F1D16;
            border: 1px solid #1E3529;
            border-top: 3px solid #34D399;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            height: 100%;
        }
        .step-badge {
            display: inline-block;
            font-size: 0.70rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: #08100C;
            background-color: #34D399;
            padding: 2px 8px;
            border-radius: 999px;
            margin-bottom: 0.45rem;
        }
        .threat-banner {
            border-radius: 12px;
            padding: 0.95rem 1.25rem;
            margin: 0.6rem 0 1.0rem 0;
            border-left: 5px solid;
            background-color: #0F1C15;
            border-top: 1px solid #1E3529;
            border-right: 1px solid #1E3529;
            border-bottom: 1px solid #1E3529;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background-color: #0B1611;
            padding: 6px;
            border-radius: 12px;
            border: 1px solid #1E3529;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            color: #8FB39E;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            background-color: #059669 !important;
            color: #FFFFFF !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, accent: str = "#34D399") -> None:
    """Render a compact nature-inspired telemetry card."""
    st.markdown(
        f"""
        <div class="aero-card">
            <div class="aero-card-label">{label}</div>
            <div class="aero-card-value" style="color:{accent};">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_how_it_works_strip() -> None:
    """Render a plain-English 4-step visual guide to how the locust brain detects collisions."""
    st.markdown("### How the Locust Eye Detects Collisions (4 Simple Steps)")
    c1, c2, c3, c4 = st.columns(4)
    steps = [
        (
            c1,
            "STEP 1 • RETINA",
            "Spots Light Changes",
            "Splits video into <b>ON</b> (brightening) and <b>OFF</b> (darkening) motion channels — just like locust photoreceptors.",
        ),
        (
            c2,
            "STEP 2 • INHIBITION",
            "Ignores Shake & Clutter",
            "<b>Feed-Forward Inhibition</b> cancels camera shake; <b>Lateral Inhibition</b> filters out small background clutter.",
        ),
        (
            c3,
            "STEP 3 • LOOMING",
            "Measures Growth & TTC",
            "Tracks how fast an object expands (θ̇) and estimates <b>Time-to-Contact (τ)</b> in seconds.",
        ),
        (
            c4,
            "STEP 4 • DECISION",
            "Issues Risk Alert",
            "Checks if the path intersects the center corridor and assigns <b>SAFE</b>, <b>MONITOR</b>, <b>WARNING</b>, or <b>CRITICAL</b>.",
        ),
    ]
    for col, badge, title, desc in steps:
        with col:
            st.markdown(
                f"""
                <div class="step-card">
                    <div class="step-badge">{badge}</div>
                    <div style="font-weight:700; font-size:0.98rem; color:#ECFDF5; margin-bottom:0.3rem;">{title}</div>
                    <div style="font-size:0.84rem; color:#B7CEC0; line-height:1.4;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_tab_guide() -> None:
    """Render a quick-start guide explaining what each dashboard tab does."""
    st.markdown("### Where to Go Next")
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown(
            """
            <div class="aero-card">
                <div style="font-weight:700; color:#34D399; margin-bottom:0.3rem;">🎥 2. Live Detection</div>
                <div style="font-size:0.85rem; color:#B7CEC0;">
                    Upload your own MP4/AVI/MOV video, snap a webcam frame, or load a synthetic test video
                    and watch real-time collision warnings frame by frame.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            """
            <div class="aero-card">
                <div style="font-weight:700; color:#FBBF24; margin-bottom:0.3rem;">🧠 3. Biological Model</div>
                <div style="font-size:0.85rem; color:#B7CEC0;">
                    Inspect live neural heatmaps showing raw excitation, clutter suppression (lateral inhibition),
                    and the final LGMD focus area.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with g3:
        st.markdown(
            """
            <div class="aero-card">
                <div style="font-weight:700; color:#6EE7B7; margin-bottom:0.3rem;">🧪 4 & 5. Analytics & Lab</div>
                <div style="font-size:0.85rem; color:#B7CEC0;">
                    Test 6 ground-truth scenarios (approaching, receding, camera pan, clutter) and run the
                    3-way benchmark comparing Frame-Diff vs. Complete LGMD.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_threat_banner(decision: CollisionDecision) -> None:
    """Render a color-coded collision-risk warning banner with explanation."""
    color = THREAT_COLORS.get(decision.threat_level.value, "#34D399")
    st.markdown(
        f"""
        <div class="threat-banner" style="border-left-color: {color};">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span style="font-size:1.08rem; font-weight:700; color:{color};">
                    COLLISION RISK STATE: {decision.threat_level.value}
                </span>
                <span style="font-size:0.85rem; color:#8FB39E;">
                    Risk Index: <strong style="color:#ECFDF5;">{decision.risk_score:.2f}</strong>
                </span>
            </div>
            <p style="margin:0.4rem 0 0.2rem 0; color:#E2ECE6; font-size:0.92rem;">
                {decision.reason}
            </p>
            <p style="margin:0; color:#8FB39E; font-size:0.84rem;">
                <strong>Guidance:</strong> {decision.recommended_action}
                <em>(Probabilistic visual risk estimate — not a guaranteed collision prediction.)</em>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_about_section() -> None:
    """Render the About, Biological Background, and Industry Applications section."""
    st.subheader("Biological Inspiration & Scientific Background")
    st.markdown(
        """
        Locusts (*Schistocerca gregaria*) navigate dense swarms and avoid predators using a pair of
        identified visual interneurons: the **Lobula Giant Movement Detector (LGMD)** and its
        postsynaptic partner, the **Descending Contralateral Movement Detector (DCMD)**.

        Unlike conventional deep-learning object detectors that classify *what* an object is before
        estimating distance, the LGMD computes **looming** (accelerating angular expansion) directly
        from retinotopic luminance transients:
        1. **ON/OFF Lamina Channels:** Photoreceptor luminance increments (ON) and decrements (OFF)
           are half-wave rectified.
        2. **Excitatory Dendritic Fan:** Retinotopic ON/OFF transients summate across the LGMD arbor.
        3. **Lateral Inhibition:** Delayed surround inhibition suppresses scattered clutter and
           non-expanding translational motion.
        4. **Feed-Forward Inhibition (FFI):** Whole-field coherent motion (camera ego-motion or
           saccades) triggers global inhibition to prevent false collision alarms.
        5. **Time-to-Contact (τ):** Optical expansion $\\theta$ and expansion rate $\\dot{\\theta}$
           yield $\\tau = \\theta / \\dot{\\theta}$.
        """
    )

    st.subheader("Technology Stack (Software-Only Architecture)")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            - **Python 3.10+** — Core runtime
            - **OpenCV** — Frame capture, resizing, contours, synthetic video generation
            - **NumPy & SciPy** — Retinotopic array math, 2D surround convolution, signal filtering
            """
        )
    with col2:
        st.markdown(
            """
            - **Streamlit & Plotly** — Interactive telemetry dashboard & real-time graphs
            - **Pandas & psutil** — Detection logging, CSV export, CPU/RAM profiling
            - **Pytest** — Automated unit testing for LGMD, looming, and decision logic
            """
        )

    st.subheader("Potential Industry Applications & Stakeholders")
    st.info(
        "The organizations listed below are presented as **potential industry stakeholders and "
        "application domains** where bio-inspired low-compute collision avoidance is relevant. "
        "This project does not claim that any listed company uses this specific implementation."
    )
    app_cols = st.columns(2)
    with app_cols[0]:
        st.markdown(
            """
            - **Autonomous Drones & UAVs:** Lightweight sense-and-avoid backup on micro-UAVs
              *(e.g., Skydio, Zipline, DJI, ideaForge, Asteria Aerospace)*.
            - **Autonomous Mobile Robots (AMRs):** Warehouse & indoor obstacle braking
              *(e.g., ABB Robotics, Boston Dynamics)*.
            - **Automotive ADAS:** Ultra-low-latency pre-crash looming cueing
              *(e.g., Bosch, Mobileye)*.
            """
        )
    with app_cols[1]:
        st.markdown(
            """
            - **Power-Line & Infrastructure Inspection:** Detecting thin wires/poles during close-range flight.
            - **Search-and-Rescue Robotics:** Navigation in GPS-denied, cluttered disaster zones.
            - **Edge AI & Embedded Computer Vision:** Sub-millisecond CPU/DSP execution
              *(e.g., Tata Elxsi, NVIDIA edge platforms)*.
            """
        )

    st.subheader("Key Scientific References")
    st.markdown(
        """
        - Rind, F. C., & Bramwell, D. I. (1996). *Neural network based on the input organization of
          an identified neuron signaling impending collision.* Journal of Neurophysiology, 75(3), 967–985.
        - Yue, S., & Rind, F. C. (2006). *Collision detection in complex dynamic scenes using an
          LGMD-based visual neural network with feature enhancement.* IEEE Transactions on Neural Networks, 17(3), 705–716.
        - Gabbiani, F., Krapp, H. G., Koch, C., & Laurent, G. (2002). *Multiplicative computation in
          a visual neuron sensitive to looming.* Nature, 420, 320–324.
        """
    )
