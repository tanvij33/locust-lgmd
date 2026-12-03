# LOCUST LGMD

**Bio-inspired Visual Collision Detection and Avoidance System** *(Software-Only Simulation & Telemetry Dashboard)*

---

## 1. Project Overview

**LOCUST LGMD** recreates simplified computational principles of the locust **Lobula Giant Movement Detector (LGMD)** and **Descending Contralateral Movement Detector (DCMD)** visual pathway using Python, OpenCV, NumPy, SciPy, and Streamlit.

> **Central Research Question:**  
> *"Can a biologically inspired visual processing algorithm detect impending collisions efficiently without relying on computationally expensive object recognition models?"*

This project is **100% software-only** — it requires no drone, Raspberry Pi, Jetson Nano, or external sensors. All validation can be performed locally using uploaded videos, an optional webcam, or the built-in **Synthetic Video Generator**.

---

## 2. Project Structure

```text
locust-lgmd/
├── app.py                        # Streamlit interactive dashboard
├── requirements.txt              # Python dependencies
├── README.md                     # Documentation & launch guide
├── core/
│   ├── preprocessing.py          # Resizing, grayscale, Gaussian blur, ON/OFF channels
│   ├── excitation.py             # Retinotopic excitatory dendritic layer (P-layer)
│   ├── feedforward_inhibition.py # Global FFI suppressing whole-field ego-motion
│   ├── lateral_inhibition.py     # Delayed surround inhibition & spatial grouping
│   ├── lgmd_model.py             # Integrated LGMD membrane & temporal smoothing
│   ├── looming_detector.py       # Angular expansion (theta_dot), TTC (tau), path check
│   └── decision_engine.py        # SAFE / MONITOR / WARNING / CRITICAL classification
├── simulation/
│   ├── generate_scenarios.py     # 6 OpenCV synthetic test scenarios + ground truth
│   └── test_scenarios.py         # Scenario execution & trace recording
├── evaluation/
│   ├── metrics.py                # Accuracy, Precision, Recall, F1, FPR, FNR
│   ├── latency.py                # Per-frame latency, FPS, CPU & RAM profiling
│   └── benchmark.py              # 3-way comparison (Frame-Diff vs LGMD ablation vs Full LGMD)
├── dashboard/
│   ├── visualizations.py         # Plotly telemetry graphs & OpenCV HUD overlays
│   └── components.py             # Aerospace dark-mode CSS, cards, banners, about info
├── data/
│   └── generated/                # Generated synthetic MP4/AVI test videos
└── tests/
    ├── test_lgmd.py              # Unit tests for preprocessing & LGMD layers
    ├── test_looming.py           # Unit tests for TTC math, safeguards, & trajectories
    └── test_decisions.py         # Unit tests for decision logic & end-to-end scenarios
```

---

## 3. Biological Mechanisms vs. Engineering Approximations

| Mechanism | Biological Inspiration (Locust Optic Lobe) | Engineering Approximation in Code |
| :--- | :--- | :--- |
| **ON/OFF Channels** | Lamina monopolar cells L1/L2 rectify luminance increments & decrements | Half-wave rectified temporal frame differences (`on_channel`, `off_channel`) |
| **Excitation** | Retinotopic summation onto LGMD dendritic fan | Weighted sum of ON/OFF channels with 1-step persistence |
| **Lateral Inhibition** | Delayed surround inhibition across medullary columns | 2D surround convolution on previous-frame excitation + 3×3 spatial grouping |
| **Feed-Forward Inhibition (FFI)** | Large-field neuron vetoing whole-field saccades | Global mean activity × nonlinear spatial coverage multiplier |
| **Time-to-Contact (τ)** | Multiplicative angular size/velocity tuning in LGMD/DCMD | Contour equivalent-diameter $\theta$, sliding-window $\dot{\theta}$, $\tau = \theta / \dot{\theta}$ with zero-rate safeguards |

---

## 4. Dashboard Sidebar Parameters Explained

### LGMD Neural Parameters
- **Enable Feed-Forward Inhibition (FFI)** *(Default: On)*: Enables global inhibition that sums activity across the entire visual field. When a large fraction of the frame moves coherently (e.g., camera panning or ego-motion), FFI vetoes the LGMD output to prevent false collision alarms.
- **Enable Lateral Inhibition** *(Default: On)*: Enables delayed 2D surround inhibition and 3×3 spatial grouping. Suppresses scattered local clutter and non-expanding translational motion while allowing coherent expanding edges to pass through.
- **FFI Gain** *(0.5 – 5.0, Default: 2.2)*: Controls how strongly whole-field motion suppresses the LGMD membrane potential. Higher values make the detector more aggressive at rejecting camera movement, while lower values increase sensitivity.
- **Lateral Inhibition Weight** *(0.1 – 1.5, Default: 0.85)*: Controls the strength of the delayed surround inhibition subtracted from each pixel's excitation. Higher values sharpen edge selectivity and filter out cluttered backgrounds.
- **Temporal Smoothing (α)** *(0.1 – 0.9, Default: 0.45)*: Exponential moving average factor across consecutive frames. Higher α reacts faster to sudden looming, while lower α produces a smoother, noise-resistant activation curve.

### Decision Thresholds
- **Critical TTC (s)** *(0.5 – 3.0 s, Default: 1.6 s)*: Maximum estimated Time-to-Contact ($\tau = \theta / \dot{\theta}$) required to trigger a **CRITICAL** alert (when LGMD activation is also above the critical threshold and the object is on a collision path).
- **Warning TTC (s)** *(1.5 – 6.0 s, Default: 3.2 s)*: Estimated Time-to-Contact horizon below which an approaching object on a collision course triggers a **WARNING** state.
- **Critical LGMD Activation** *(0.40 – 0.95, Default: 0.65)*: Minimum smoothed LGMD activation score required (alongside Critical TTC) to classify the situation as **CRITICAL**.

---

## 5. Quick Start & Local Launch

```bash
cd ~/Desktop/locust-lgmd

# Activate the virtual environment
source .venv/bin/activate

# Install dependencies (first time)
python -m pip install -r requirements.txt

# Run unit tests
python -m pytest tests -v

# Launch the interactive Streamlit dashboard
python -m streamlit run app.py
```

---

## 6. Potential Industry Applications

Low-compute, non-semantic looming detection is relevant as a lightweight sense-and-avoid layer in:
- **Autonomous Drones & UAVs** *(e.g., Skydio, Zipline, DJI, ideaForge, Asteria Aerospace)*
- **Autonomous Mobile Robots** *(e.g., ABB Robotics, Boston Dynamics)*
- **Automotive ADAS & Edge AI** *(e.g., Bosch, Mobileye, Tata Elxsi, NVIDIA)*
- **Power-Line Inspection & Search-and-Rescue Robotics**

*(Listed organizations are potential industry stakeholders and application examples; no claim is made that they use this specific implementation.)*
