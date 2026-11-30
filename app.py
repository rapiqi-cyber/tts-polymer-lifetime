"""
Time-Temperature Superposition (TTS) and Polymer Lifetime Prediction
Interactive Scientific Dashboard (Streamlit)

Designed for Materials Engineering research demonstrations and university lectures.
"""

from __future__ import annotations

import os
from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from plotting import (
    figure_to_png_bytes,
    plot_isothermal_relaxation,
    plot_long_term_prediction,
    plot_master_curve,
    plot_physical_aging,
    plot_shift_factors,
    plot_tts_shifting,
)
from tts_engine import (
    POLYMER_PRESETS,
    SimulationConfig,
    compute_theoretical_log10_aT,
    fit_shift_factor_models,
    format_duration_human,
    optimize_master_curve,
    predict_long_term_performance,
    simulate_physical_aging,
    simulate_relaxation_dataset,
    validate_and_load_csv,
)

# ---------------------------------------------------------------------------
# Page configuration & minimal scientific styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Time–Temperature Superposition (TTS) & Polymer Lifetime Prediction",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: light !important;
    }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
    header[data-testid="stHeader"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #F8FAFC !important;
        border-right: 1px solid #E2E8F0 !important;
        color: #0F172A !important;
    }
    section[data-testid="stSidebar"] *,
    .stApp p, .stApp span, .stApp label, .stApp li,
    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stCaptionContainer"] {
        color: #0F172A !important;
    }
    div[data-testid="stCaptionContainer"] p {
        color: #475569 !important;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #0F172A !important;
        letter-spacing: -0.015em;
    }
    /* Inputs, number inputs, text inputs, selectboxes */
    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div,
    .stNumberInput input,
    .stTextInput input {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border-color: #CBD5E1 !important;
    }
    .stNumberInput button {
        background-color: #F1F5F9 !important;
        color: #0F172A !important;
    }
    /* Tabs */
    button[data-baseweb="tab"] p {
        color: #475569 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #1D4ED8 !important;
        font-weight: 600 !important;
    }
    /* Metrics */
    div[data-testid="stMetric"] {
        background-color: #F8FAFC !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 6px;
        padding: 0.65rem 0.85rem;
    }
    div[data-testid="stMetricLabel"] p {
        color: #475569 !important;
    }
    div[data-testid="stMetricValue"] div {
        color: #0F172A !important;
    }
    /* Download / action buttons */
    .stDownloadButton button, .stButton button {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #CBD5E1 !important;
    }
    .stDownloadButton button:hover, .stButton button:hover {
        border-color: #1D4ED8 !important;
        color: #1D4ED8 !important;
    }
    .sci-banner {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #1D4ED8;
        border-radius: 6px;
        padding: 0.85rem 1.1rem;
        margin-bottom: 1rem;
        font-size: 0.93rem;
        color: #1E293B !important;
    }
    .sci-warn {
        background-color: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #D97706;
        border-radius: 6px;
        padding: 0.85rem 1.1rem;
        margin: 0.75rem 0;
        font-size: 0.92rem;
        color: #78350F !important;
    }
    .badge-sim {
        display: inline-block;
        background: #EFF6FF;
        color: #1D4ED8 !important;
        border: 1px solid #BFDBFE;
        border-radius: 999px;
        padding: 0.15rem 0.65rem;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .badge-exp {
        display: inline-block;
        background: #ECFDF5;
        color: #047857 !important;
        border: 1px solid #A7F3D0;
        border-radius: 999px;
        padding: 0.15rem 0.65rem;
        font-size: 0.78rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _parse_temp_list(raw: str, fallback: List[float]) -> List[float]:
    try:
        vals = [float(x.strip()) for x in raw.split(",") if x.strip() != ""]
        vals = sorted(set(vals))
        return vals if len(vals) >= 2 else fallback
    except ValueError:
        return fallback


def _init_material_state(material_name: str) -> None:
    preset = POLYMER_PRESETS[material_name]
    st.session_state["selected_material"] = material_name
    st.session_state["tg_c"] = preset.tg_c
    st.session_state["t_ref_c"] = preset.t_ref_c
    st.session_state["temps_str"] = ", ".join(f"{t:g}" for t in preset.test_temps_c)
    st.session_state["e0_mpa"] = preset.e0_mpa
    st.session_state["e_inf_frac"] = preset.e_inf_fraction
    st.session_state["ea_kj_mol"] = preset.ea_kj_mol
    st.session_state["wlf_c1"] = preset.wlf_c1
    st.session_state["wlf_c2"] = preset.wlf_c2
    st.session_state["min_modulus_mpa"] = preset.default_min_modulus_mpa
    st.session_state["aging_mu"] = preset.aging_mu


if "selected_material" not in st.session_state:
    _init_material_state("Rigid PVC (uPVC)")
    st.session_state["strain_pct"] = 0.1
    st.session_state["duration_s"] = 3600.0
    st.session_state["noise_pct"] = 0.0
    st.session_state["shift_model"] = "Arrhenius"


# ---------------------------------------------------------------------------
# Sidebar — Global Experimental Parameters
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### Experimental Controls")
    data_mode = st.radio(
        "Data Source",
        options=["Simulated (Illustrative Model)", "Experimental CSV Upload"],
        index=0,
        help="Switch between the built-in generalized Maxwell simulation and your own CSV stress relaxation data.",
    )

    material_choice = st.selectbox(
        "Polymer Material Preset",
        options=list(POLYMER_PRESETS.keys()),
        index=list(POLYMER_PRESETS.keys()).index(st.session_state["selected_material"]),
    )
    if material_choice != st.session_state["selected_material"]:
        _init_material_state(material_choice)
        st.rerun()

    st.caption(POLYMER_PRESETS[material_choice].description)

    st.divider()
    st.markdown("#### Thermal & Mechanical Settings")
    tg_c = st.number_input("Glass Transition Temperature, Tg (°C)", min_value=-150.0, max_value=300.0, step=1.0, key="tg_c")
    t_ref_c = st.number_input("Reference Temperature, T_ref (°C)", min_value=-100.0, max_value=250.0, step=1.0, key="t_ref_c")

    temps_str = st.text_input(
        "Testing Temperatures (°C, comma-separated)",
        key="temps_str",
        help="Enter at least two testing temperatures, e.g. 25, 40, 50, 60, 70",
    )
    test_temps = _parse_temp_list(temps_str, POLYMER_PRESETS[material_choice].test_temps_c)

    strain_pct = st.number_input(
        "Applied Constant Strain (%)",
        min_value=0.01,
        max_value=5.0,
        step=0.05,
        format="%.2f",
        key="strain_pct",
    )
    e0_mpa = st.number_input(
        "Initial Relaxation Modulus, E0 (MPa)",
        min_value=10.0,
        max_value=20000.0,
        step=100.0,
        key="e0_mpa",
    )
    e_inf_frac = st.slider(
        "Equilibrium Plateau Ratio (E_inf / E0)",
        min_value=0.0,
        max_value=0.60,
        step=0.02,
        key="e_inf_frac",
        help="Non-zero E_inf reflects glassy/entangled solid behavior without forcing artificial terminal liquid flow.",
    )
    duration_s = st.number_input(
        "Experimental Duration (seconds)",
        min_value=60.0,
        max_value=1000000.0,
        step=600.0,
        key="duration_s",
    )

    st.divider()
    st.markdown("#### Shift Factor Model")
    shift_model = st.selectbox("Theoretical Shift Model", ["Arrhenius", "WLF"], key="shift_model")
    ea_kj_mol = st.number_input("Activation Energy, Ea (kJ/mol)", min_value=10.0, max_value=600.0, step=5.0, key="ea_kj_mol")
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        wlf_c1 = st.number_input("WLF C1", min_value=0.5, max_value=100.0, step=0.5, key="wlf_c1")
    with col_c2:
        wlf_c2 = st.number_input("WLF C2 (K)", min_value=5.0, max_value=500.0, step=1.0, key="wlf_c2")

    st.divider()
    st.markdown("#### Service Criterion & Noise")
    min_modulus_mpa = st.number_input(
        "Minimum Acceptable Modulus (MPa)",
        min_value=1.0,
        max_value=20000.0,
        step=50.0,
        key="min_modulus_mpa",
    )
    noise_pct = st.slider(
        "Simulated Measurement Noise (%)",
        min_value=0.0,
        max_value=3.0,
        step=0.1,
        key="noise_pct",
        help="Optional synthetic Gaussian noise to demonstrate experimental scatter.",
    )


# ---------------------------------------------------------------------------
# Build Active Dataset (Simulated vs Experimental CSV)
# ---------------------------------------------------------------------------

sim_config = SimulationConfig(
    material=material_choice,
    tg_c=float(tg_c),
    t_ref_c=float(t_ref_c),
    test_temps_c=test_temps,
    applied_strain_pct=float(strain_pct),
    e0_mpa=float(e0_mpa),
    e_inf_fraction=float(e_inf_frac),
    duration_s=float(duration_s),
    n_points=80,
    shift_model=shift_model,
    ea_kj_mol=float(ea_kj_mol),
    wlf_c1=float(wlf_c1),
    wlf_c2=float(wlf_c2),
    min_acceptable_modulus_mpa=float(min_modulus_mpa),
    noise_level_pct=float(noise_pct),
)

active_df: pd.DataFrame | None = None
true_log_aT: Dict[float, float] = {}
sim_warn: str | None = None
csv_errors: List[str] = []
csv_warnings: List[str] = []
is_experimental = False

if data_mode == "Experimental CSV Upload":
    # CSV uploader is placed in Tab 1, but we read session_state if already uploaded
    uploaded_df = st.session_state.get("uploaded_exp_df", None)
    if uploaded_df is not None:
        active_df = uploaded_df
        is_experimental = True

if active_df is None:
    active_df, true_log_aT, sim_warn = simulate_relaxation_dataset(sim_config)
    data_source_label = "Simulated — Illustrative Parameters"
else:
    data_source_label = "Experimental Data (Uploaded CSV)"


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("Time–Temperature Superposition (TTS) and Polymer Lifetime Prediction")
badge_html = (
    '<span class="badge-exp">EXPERIMENTAL CSV DATA</span>'
    if is_experimental
    else '<span class="badge-sim">ILLUSTRATIVE SIMULATION</span>'
)
st.markdown(
    f"{badge_html} &nbsp; **Material:** {material_choice} &nbsp;|&nbsp; "
    f"**$T_g$:** {tg_c:g} °C &nbsp;|&nbsp; **$T_{{ref}}$:** {t_ref_c:g} °C &nbsp;|&nbsp; "
    f"**Shift Convention:** $a_T = \\tau(T)/\\tau(T_{{ref}})$, $t_r = t/a_T$",
    unsafe_allow_html=True,
)

if sim_warn:
    st.warning(sim_warn)

# Run numerical master curve optimization on the active dataset
active_temps = sorted(active_df["Temperature_C"].unique().tolist())
mc_result = optimize_master_curve(active_df, float(t_ref_c))

opt_temps_arr = np.array(sorted(mc_result.optimized_log_aT.keys()), dtype=float)
opt_log_aT_arr = np.array([mc_result.optimized_log_aT[t] for t in opt_temps_arr], dtype=float)
shift_fit_result = fit_shift_factor_models(opt_temps_arr, opt_log_aT_arr, mc_result.anchor_temp_c)


# ---------------------------------------------------------------------------
# Six-Tab Scientific Layout
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Experimental Setup",
        "2. Stress Relaxation",
        "3. Time–Temperature Superposition",
        "4. Master Curve",
        "5. Long-Term Prediction",
        "6. Physical Aging",
    ]
)

# ===========================================================================
# TAB 1: EXPERIMENTAL SETUP & CSV IMPORT
# ===========================================================================
with tab1:
    st.subheader("Experimental Design & Data Input")

    st.markdown(
        """
        <div class="sci-banner">
        <strong>Scientific Distinction:</strong> Default parameters for rigid unplasticized PVC (uPVC) and
        other polymer presets are <em>illustrative</em> parameters intended for teaching and demonstrating
        Time–Temperature Superposition (TTS). They are not experimentally certified material allowables.
        Switch to <strong>Experimental CSV Upload</strong> in the sidebar to analyze your own laboratory data.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.15, 1.0])
    with col_left:
        st.markdown("#### Active Configuration Summary")
        summary_rows = [
            ("Data Source", data_source_label),
            ("Material", material_choice),
            ("Glass Transition Temperature (Tg)", f"{tg_c:g} °C"),
            ("Reference Temperature (T_ref)", f"{t_ref_c:g} °C"),
            ("Testing Temperatures", ", ".join(f"{t:g} °C" for t in active_temps)),
            ("Applied Constant Strain", f"{strain_pct:.2f}% ({strain_pct/100:.5f})"),
            ("Initial Relaxation Modulus (E0)", f"{e0_mpa:,.1f} MPa"),
            ("Experimental Duration", f"{duration_s:,.0f} s ({format_duration_human(duration_s)})"),
            ("Theoretical Shift Model", f"{shift_model} (Ea = {ea_kj_mol:g} kJ/mol | C1 = {wlf_c1:g}, C2 = {wlf_c2:g} K)"),
            ("Minimum Acceptable Modulus", f"{min_modulus_mpa:,.1f} MPa"),
        ]
        st.dataframe(
            pd.DataFrame(summary_rows, columns=["Parameter", "Value"]),
            hide_index=True,
            width="stretch",
        )

    with col_right:
        st.markdown("#### Experimental Data Import (CSV)")
        st.write(
            "Upload a CSV file containing `Temperature_C`, `Time_s`, `Stress_MPa`, and `Strain` "
            "(dimensionless, e.g., `0.001` for 0.1%). Relaxation modulus is calculated as "
            "$E(t) = \\sigma(t) / \\varepsilon$."
        )
        uploaded_file = st.file_uploader("Upload Stress Relaxation CSV", type=["csv"])

        sample_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_data.csv")
        c_btn1, c_btn2 = st.columns(2)
        with c_btn1:
            if os.path.exists(sample_path):
                with open(sample_path, "rb") as f:
                    st.download_button(
                        "Download sample_data.csv",
                        data=f.read(),
                        file_name="sample_data.csv",
                        mime="text/csv",
                        width="stretch",
                    )
        with c_btn2:
            if st.button("Clear Uploaded CSV", width="stretch"):
                st.session_state["uploaded_exp_df"] = None
                st.rerun()

        if uploaded_file is not None:
            try:
                raw_csv = pd.read_csv(uploaded_file)
                cleaned, errs, warns = validate_and_load_csv(raw_csv)
                for e in errs:
                    st.error(e)
                for w in warns:
                    st.warning(w)
                if cleaned is not None:
                    st.session_state["uploaded_exp_df"] = cleaned
                    st.success(
                        f"Validated {len(cleaned)} rows across "
                        f"{cleaned['Temperature_C'].nunique()} temperatures. "
                        "Select 'Experimental CSV Upload' in the sidebar to analyze this dataset."
                    )
            except Exception as exc:
                st.error(f"Could not parse CSV file: {exc}")

    st.markdown("#### Active Dataset Preview")
    st.dataframe(active_df.head(15), width="stretch", hide_index=True)

    with st.expander("Governing Viscoelastic Equations & Assumptions"):
        st.latex(r"E(t) = E_\infty + \sum_{i=1}^{N} E_i \exp\!\left(-\frac{t}{\tau_i}\right)")
        st.latex(r"a_T = \frac{\tau(T)}{\tau(T_{\text{ref}})}, \qquad t_r = \frac{t}{a_T}")
        st.latex(r"\text{Arrhenius: } \log_{10}(a_T) = \frac{E_a}{2.3026\, R}\left(\frac{1}{T} - \frac{1}{T_{\text{ref}}}\right)")
        st.latex(r"\text{WLF: } \log_{10}(a_T) = \frac{-C_1 (T - T_{\text{ref}})}{C_2 + (T - T_{\text{ref}})}")
        st.markdown(
            "- **Thermorheological simplicity:** Assumes all relaxation mechanisms share the same temperature dependence.\n"
            "- **Linear viscoelasticity:** Assumes small constant strain (e.g., 0.1%) where $E(t) = \\sigma(t)/\\varepsilon$ is independent of strain magnitude.\n"
            "- **Applicability:** Arrhenius is commonly used below $T_g$ (glassy state), whereas WLF is classically derived for $T_g \\le T \\le T_g + 100\\,^\\circ\\text{C}$."
        )


# ===========================================================================
# TAB 2: STRESS RELAXATION (GRAPH 1)
# ===========================================================================
with tab2:
    st.subheader("Graph 1 — Isothermal Stress Relaxation at Different Temperatures")
    st.write(
        "Individual isothermal stress relaxation curves $E(t)$ plotted on log–log axes. "
        "At higher temperatures, increased polymer chain mobility accelerates stress relaxation."
    )

    m1, m2, m3, m4 = st.columns(4)
    cold_t, hot_t = active_temps[0], active_temps[-1]
    cold_sub = active_df[active_df["Temperature_C"] == cold_t]
    hot_sub = active_df[active_df["Temperature_C"] == hot_t]
    m1.metric("Temperatures Tested", f"{len(active_temps)}")
    m2.metric(f"End Modulus ({cold_t:g} °C)", f"{cold_sub['Modulus_MPa'].iloc[-1]:,.1f} MPa")
    m3.metric(f"End Modulus ({hot_t:g} °C)", f"{hot_sub['Modulus_MPa'].iloc[-1]:,.1f} MPa")
    m4.metric("Time Window", f"{active_df['Time_s'].min():g} – {active_df['Time_s'].max():,.0f} s")

    fig1 = plot_isothermal_relaxation(active_df, data_source_label=data_source_label, material_name=material_choice)
    st.pyplot(fig1, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download Graph 1 (PNG, 300 DPI)",
            data=figure_to_png_bytes(fig1, dpi=300),
            file_name="graph1_stress_relaxation_300dpi.png",
            mime="image/png",
            width="stretch",
        )
    with c2:
        st.download_button(
            "Export Relaxation Data (CSV)",
            data=active_df.to_csv(index=False).encode("utf-8"),
            file_name="stress_relaxation_data.csv",
            mime="text/csv",
            width="stretch",
        )
    plt.close(fig1)


# ===========================================================================
# TAB 3: TIME-TEMPERATURE SUPERPOSITION (GRAPH 2)
# ===========================================================================
with tab3:
    st.subheader("Graph 2 — Interactive Time–Temperature Superposition (Horizontal Shifting)")
    st.write(
        "Use the slider below (0% to 100%) to observe how isothermal curves translate horizontally "
        "along the log-time axis while preserving each curve's exact shape: "
        "**colder curves shift left**, **the reference curve remains stationary**, and **hotter curves shift right**."
    )

    col_ctl1, col_ctl2, col_ctl3 = st.columns([1.2, 1.2, 1.0])
    with col_ctl1:
        tts_ref_temp = st.selectbox(
            "Reference Temperature for Shifting (°C)",
            options=active_temps,
            index=active_temps.index(min(active_temps, key=lambda x: abs(x - float(t_ref_c)))),
        )
    with col_ctl2:
        tts_source = st.selectbox(
            "Shift Factor Basis",
            options=["Arrhenius Equation", "WLF Equation", "Numerically Optimized (Overlap)"],
            index=0 if shift_model == "Arrhenius" else 1,
        )
    with col_ctl3:
        show_ghosts = st.checkbox("Show original unshifted curves (dashed)", value=True)

    shift_pct = st.slider(
        "Horizontal Superposition Progress (%)",
        min_value=0,
        max_value=100,
        value=100,
        step=5,
        help="0% = unshifted isothermal curves; 100% = full horizontal shift t_r = t / a_T.",
    )

    if tts_source == "Numerically Optimized (Overlap)":
        mc_tab3 = optimize_master_curve(active_df, float(tts_ref_temp))
        tab3_log_aT = mc_tab3.optimized_log_aT
        tab3_warn = None
    elif tts_source == "Arrhenius Equation":
        vals, tab3_warn = compute_theoretical_log10_aT(
            np.array(active_temps), float(tts_ref_temp), "Arrhenius", float(ea_kj_mol), float(wlf_c1), float(wlf_c2)
        )
        tab3_log_aT = {t: float(v) for t, v in zip(active_temps, vals)}
    else:
        vals, tab3_warn = compute_theoretical_log10_aT(
            np.array(active_temps), float(tts_ref_temp), "WLF", float(ea_kj_mol), float(wlf_c1), float(wlf_c2)
        )
        tab3_log_aT = {t: (0.0 if np.isnan(v) else float(v)) for t, v in zip(active_temps, vals)}

    if tab3_warn:
        st.warning(tab3_warn)

    fig2 = plot_tts_shifting(
        active_df,
        log_aT_map=tab3_log_aT,
        t_ref_c=float(tts_ref_temp),
        shift_fraction=shift_pct / 100.0,
        model_label=tts_source,
        show_ghosts=show_ghosts,
    )
    st.pyplot(fig2, width="stretch")

    # Shift factor summary table
    shift_rows = []
    for t in active_temps:
        la = tab3_log_aT.get(t, 0.0)
        direction = "Stationary (Ref)" if abs(t - tts_ref_temp) < 1e-6 else ("Left (shorter t_r)" if la > 0 else "Right (longer t_r)")
        shift_rows.append(
            {
                "Temperature_C": t,
                "log10_aT": round(la, 4),
                "aT": float(10.0 ** la),
                "Applied_log10_aT": round(la * shift_pct / 100.0, 4),
                "Shift_Direction": direction,
            }
        )
    shift_table_df = pd.DataFrame(shift_rows)
    st.dataframe(shift_table_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download Graph 2 (PNG, 300 DPI)",
            data=figure_to_png_bytes(fig2, dpi=300),
            file_name=f"graph2_tts_shifting_{shift_pct}pct_300dpi.png",
            mime="image/png",
            width="stretch",
        )
    with c2:
        st.download_button(
            "Export Shift Factors (CSV)",
            data=shift_table_df.to_csv(index=False).encode("utf-8"),
            file_name="tts_shift_factors.csv",
            mime="text/csv",
            width="stretch",
        )
    plt.close(fig2)


# ===========================================================================
# TAB 4: MASTER CURVE & SHIFT FACTOR COMPARISON (GRAPHS 3 & 4)
# ===========================================================================
with tab4:
    st.subheader("Graph 3 — Numerically Optimized Master Curve")

    if not mc_result.superimposable:
        st.error(
            "Superposition Warning: The isothermal curves could not be adequately superimposed "
            "with horizontal shifting alone. Review the diagnostic warnings below."
        )
    for w in mc_result.warnings:
        st.warning(w)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Master Curve R² (log E)", f"{mc_result.r2_log_e:.5f}")
    k2.metric("Fitting Error (RMSE)", f"{mc_result.rmse_mpa:.2f} MPa")
    k3.metric("Log-Space RMSE", f"{mc_result.rmse_log_e:.5f}")
    k4.metric("Fitted Plateau E_inf", f"{mc_result.prony_e_inf:,.1f} MPa")

    fig3 = plot_master_curve(
        mc_result,
        min_acceptable_modulus_mpa=float(min_modulus_mpa),
        data_source_label=data_source_label,
    )
    st.pyplot(fig3, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download Graph 3 — Master Curve (PNG, 300 DPI)",
            data=figure_to_png_bytes(fig3, dpi=300),
            file_name="graph3_master_curve_300dpi.png",
            mime="image/png",
            width="stretch",
        )
    with c2:
        st.download_button(
            "Export Master Curve Dataset (CSV)",
            data=mc_result.shifted_df.to_csv(index=False).encode("utf-8"),
            file_name="master_curve_shifted_data.csv",
            mime="text/csv",
            width="stretch",
        )
    plt.close(fig3)

    st.divider()
    st.subheader("Graph 4 — Shift Factor vs Temperature (Arrhenius vs WLF)")

    fig4 = plot_shift_factors(
        opt_temps_arr,
        opt_log_aT_arr,
        t_ref_c=mc_result.anchor_temp_c,
        tg_c=float(tg_c),
        fit_res=shift_fit_result,
    )
    st.pyplot(fig4, width="stretch")

    fit_comp_df = pd.DataFrame(
        [
            {
                "Model": "Arrhenius",
                "Fitted Parameters": f"Ea = {shift_fit_result.arrhenius_ea_kj_mol:.2f} kJ/mol",
                "R²": round(shift_fit_result.arrhenius_r2, 5),
                "RMSE (decades)": round(shift_fit_result.arrhenius_rmse, 5),
                "Physical Applicability": "Sub-Tg glassy regime & thermally activated processes",
            },
            {
                "Model": "WLF",
                "Fitted Parameters": f"C1 = {shift_fit_result.wlf_c1:.2f}, C2 = {shift_fit_result.wlf_c2:.2f} K",
                "R²": round(shift_fit_result.wlf_r2, 5),
                "RMSE (decades)": round(shift_fit_result.wlf_rmse, 5),
                "Physical Applicability": "Glass transition & rubbery regime (Tg <= T <= Tg + 100 °C)",
            },
        ]
    )
    st.dataframe(fit_comp_df, width="stretch", hide_index=True)

    c3, c4 = st.columns(2)
    with c3:
        st.download_button(
            "Download Graph 4 — Shift Factors (PNG, 300 DPI)",
            data=figure_to_png_bytes(fig4, dpi=300),
            file_name="graph4_shift_factors_300dpi.png",
            mime="image/png",
            width="stretch",
        )
    with c4:
        st.download_button(
            "Export Shift Model Fit Summary (CSV)",
            data=fit_comp_df.to_csv(index=False).encode("utf-8"),
            file_name="shift_model_comparison.csv",
            mime="text/csv",
            width="stretch",
        )
    plt.close(fig4)


# ===========================================================================
# TAB 5: LONG-TERM PERFORMANCE PREDICTION
# ===========================================================================
with tab5:
    st.subheader("Long-Term Modulus Prediction & Stiffness Threshold Analysis")

    horizon_df, t_threshold_s, threshold_msg = predict_long_term_performance(
        mc_result, float(min_modulus_mpa)
    )

    if t_threshold_s is None:
        st.info(threshold_msg)
    else:
        st.success(threshold_msg)

    m1, m2, m3 = st.columns(3)
    mod_1y = horizon_df.loc[horizon_df["Horizon"] == "1 year", "Predicted_Modulus_MPa"].iloc[0]
    mod_10y = horizon_df.loc[horizon_df["Horizon"] == "10 years", "Predicted_Modulus_MPa"].iloc[0]
    mod_50y = horizon_df.loc[horizon_df["Horizon"] == "50 years", "Predicted_Modulus_MPa"].iloc[0]
    m1.metric("Predicted Modulus (1 year)", f"{mod_1y:,.1f} MPa")
    m2.metric("Predicted Modulus (10 years)", f"{mod_10y:,.1f} MPa")
    m3.metric("Predicted Modulus (50 years)", f"{mod_50y:,.1f} MPa")

    fig5 = plot_long_term_prediction(
        mc_result,
        min_acceptable_modulus_mpa=float(min_modulus_mpa),
        time_to_threshold_s=t_threshold_s,
    )
    st.pyplot(fig5, width="stretch")

    st.markdown("#### Predicted Relaxation Modulus Across Service Horizons")
    display_h = horizon_df.copy()
    display_h["Predicted_Modulus_MPa"] = display_h["Predicted_Modulus_MPa"].round(2)
    display_h["Retention_pct"] = display_h["Retention_pct"].round(1)
    display_h["Log10_Time_s"] = display_h["Log10_Time_s"].round(2)
    st.dataframe(display_h, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download Long-Term Prediction Graph (PNG, 300 DPI)",
            data=figure_to_png_bytes(fig5, dpi=300),
            file_name="graph5_long_term_prediction_300dpi.png",
            mime="image/png",
            width="stretch",
        )
    with c2:
        st.download_button(
            "Export Long-Term Predictions (CSV)",
            data=horizon_df.to_csv(index=False).encode("utf-8"),
            file_name="long_term_predictions.csv",
            mime="text/csv",
            width="stretch",
        )
    plt.close(fig5)

    st.markdown(
        """
        <div class="sci-warn">
        <strong>Engineering Interpretation & Model Limitations:</strong><br>
        1. <strong>Stiffness reduction is not material fracture:</strong> Reaching a minimum acceptable relaxation
        modulus represents a <em>serviceability / stiffness criterion</em> (e.g., excessive deflection or stress relaxation),
        not brittle fracture, creep rupture, or catastrophic product failure.<br>
        2. <strong>Extrapolation uncertainty:</strong> Predictions beyond the highest TTS-shifted time
        (highlighted in amber) rely on mathematical extrapolation of the fitted Prony series.<br>
        3. <strong>Unmodeled degradation mechanisms:</strong> Conventional TTS does not account for
        chemical/hydrolytic degradation, UV photo-oxidation, thermal dehydrochlorination (in PVC),
        environmental stress cracking, cyclic fatigue, or physical aging below <em>T<sub>g</sub></em>.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
# TAB 6: PHYSICAL AGING BELOW Tg
# ===========================================================================
with tab6:
    st.subheader("Physical Aging Below $T_g$ (Sub-$T_g$ Non-Equilibrium Viscoelasticity)")

    enable_aging = st.checkbox("Enable Physical Aging Comparison Module", value=True)
    if enable_aging:
        col_a1, col_a2, col_a3, col_a4 = st.columns(4)
        with col_a1:
            aging_temp_c = st.number_input(
                "Service / Aging Temperature (°C)",
                min_value=-100.0,
                max_value=250.0,
                value=min(float(t_ref_c), float(tg_c) - 10.0),
                step=1.0,
            )
        with col_a2:
            fresh_age_days = st.number_input(
                "Fresh Polymer Age, t_e1 (days)",
                min_value=0.05,
                max_value=30.0,
                value=1.0,
                step=0.5,
            )
        with col_a3:
            aged_age_days = st.number_input(
                "Physically Aged Polymer Age, t_e2 (days)",
                min_value=1.0,
                max_value=18250.0,
                value=365.0,
                step=30.0,
            )
        with col_a4:
            aging_mu = st.slider(
                "Struik Aging Shift Rate (μ)",
                min_value=0.10,
                max_value=1.00,
                step=0.05,
                key="aging_mu",
            )

        use_eff_time = st.checkbox(
            "Include ongoing aging during loading (Struik effective-time integral)",
            value=True,
            help="When loading time t is comparable to or exceeds material age t_e, physical aging continues during service.",
        )

        if aging_temp_c >= tg_c:
            st.warning(
                f"Selected temperature ({aging_temp_c:g} °C) is at or above Tg ({tg_c:g} °C). "
                "Physical aging occurs in the non-equilibrium glassy state below Tg; above Tg, "
                "free volume equilibrates rapidly and physical aging is erased (rejuvenation)."
            )

        aging_df = simulate_physical_aging(
            sim_config,
            aging_temp_c=float(aging_temp_c),
            fresh_age_s=float(fresh_age_days) * 86400.0,
            aged_age_s=float(aged_age_days) * 86400.0,
            mu=float(aging_mu),
            use_effective_time=use_eff_time,
            max_time_s=1e7,
        )

        a_te_val = float(aging_df["Aging_Shift_Factor_a_te"].iloc[0])
        end_e_fresh = float(aging_df["E_Fresh_MPa"].iloc[-1])
        end_e_aged = float(aging_df["E_Aged_MPa"].iloc[-1])
        end_d_fresh = float(aging_df["D_Fresh_1_per_GPa"].iloc[-1])
        end_d_aged = float(aging_df["D_Aged_1_per_GPa"].iloc[-1])

        am1, am2, am3 = st.columns(3)
        am1.metric("Aging Shift Factor (a_te)", f"{a_te_val:,.1f}×")
        am2.metric(
            "Relaxation Modulus Gain (Aged vs Fresh)",
            f"+{((end_e_aged / end_e_fresh) - 1.0) * 100.0:.1f}%",
        )
        am3.metric(
            "Creep Compliance Reduction (Aged vs Fresh)",
            f"{((end_d_aged / end_d_fresh) - 1.0) * 100.0:.1f}%",
        )

        fig6 = plot_physical_aging(
            aging_df,
            aging_temp_c=float(aging_temp_c),
            fresh_label=f"t_e = {fresh_age_days:g} d",
            aged_label=f"t_e = {aged_age_days:g} d",
            mu=float(aging_mu),
        )
        st.pyplot(fig6, width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "Download Physical Aging Graph (PNG, 300 DPI)",
                data=figure_to_png_bytes(fig6, dpi=300),
                file_name="graph6_physical_aging_300dpi.png",
                mime="image/png",
                width="stretch",
            )
        with c2:
            st.download_button(
                "Export Physical Aging Data (CSV)",
                data=aging_df.to_csv(index=False).encode("utf-8"),
                file_name="physical_aging_comparison.csv",
                mime="text/csv",
                width="stretch",
            )
        plt.close(fig6)

        st.markdown(
            """
            <div class="sci-banner">
            <strong>Why Conventional TTS Fails for Physically Aging Polymers Below <em>T<sub>g</sub></em>:</strong><br>
            Below <em>T<sub>g</sub></em>, amorphous glassy polymers such as rigid uPVC exist in a thermodynamically
            non-equilibrium state with excess free volume. Over time (increasing aging time <em>t<sub>e</sub></em>),
            gradual densification reduces free volume, slowing segmental mobility (increasing relaxation times by
            <em>a<sub>t<sub>e</sub></sub> = (t<sub>e</sub>/t<sub>e,ref</sub>)<sup>&mu;</sup></em>), increasing
            apparent stiffness, and reducing creep compliance.<br><br>
            Because the material's internal state evolves with both <em>time</em> and <em>thermal history</em>,
            conventional Time–Temperature Superposition (which assumes a stationary, thermorheologically simple state)
            cannot adequately predict long-term behavior without additional modeling such as
            <strong>Time–Aging-Time Superposition (TATS)</strong> and <strong>Struik's effective-time theory</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Enable the Physical Aging module above to compare freshly manufactured and physically aged polymer behavior below Tg.")
