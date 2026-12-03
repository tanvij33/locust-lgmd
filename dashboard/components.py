"""Reusable Streamlit UI components and aerospace dark-mode styling."""

from __future__ import annotations

import streamlit as st

from core.decision_engine import CollisionDecision, ThreatLevel
from dashboard.visualizations import THREAT_COLORS


def inject_custom_css() -> None:
    """Inject aerospace research dark-navy/charcoal theme and clean typography."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #070B14;
            color: #E2E8F0;
        }
        [data-testid="stSidebar"] {
            background-color: #0D1322;
            border-right: 1px solid #1E293B;
        }
        h1, h2, h3 {
            color: #F8FAFC;
            letter-spacing: -0.01em;
        }
        .aero-card {
            background: linear-gradient(145deg, #0F172A, #111827);
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.75rem;
        }
        .aero-card-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
            margin-bottom: 0.25rem;
        }
        .aero-card-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #00E5FF;
        }
        .threat-banner {
            border-radius: 10px;
            padding: 0.9rem 1.2rem;
            margin: 0.6rem 0 1.0rem 0;
            border-left: 5px solid;
            background-color: #0F172A;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background-color: #0D1322;
            padding: 6px;
            border-radius: 10px;
            border: 1px solid #1E293B;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 7px;
            color: #94A3B8;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            background-color: #0284C7 !important;
            color: #FFFFFF !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, accent: str = "#00E5FF") -> None:
    """Render a compact aerospace telemetry card."""
    st.markdown(
        f"""
        <div class="aero-card">
            <div class="aero-card-label">{label}</div>
            <div class="aero-card-value" style="color:{accent};">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_threat_banner(decision: CollisionDecision) -> None:
    """Render a color-coded collision-risk warning banner with explanation."""
    color = THREAT_COLORS.get(decision.threat_level.value, "#38BDF8")
    st.markdown(
        f"""
        <div class="threat-banner" style="border-color: {color};">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span style="font-size:1.1rem; font-weight:700; color:{color};">
                    COLLISION RISK STATE: {decision.threat_level.value}
                </span>
                <span style="font-size:0.85rem; color:#94A3B8;">
                    Risk Index: <strong style="color:#F8FAFC;">{decision.risk_score:.2f}</strong>
                </span>
            </div>
            <p style="margin:0.4rem 0 0.2rem 0; color:#E2E8F0; font-size:0.92rem;">
                {decision.reason}
            </p>
            <p style="margin:0; color:#94A3B8; font-size:0.84rem;">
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
