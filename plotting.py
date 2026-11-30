"""
Publication-quality Matplotlib plotting utilities for the
Time-Temperature Superposition (TTS) and Polymer Lifetime Prediction dashboard.
"""

from __future__ import annotations

import io
from typing import Dict, List, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

from tts_engine import (
    MasterCurveResult,
    SERVICE_HORIZONS,
    ShiftModelFitResult,
    arrhenius_log10_aT,
    prony_modulus,
    wlf_log10_aT,
)


def _apply_scientific_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "xtick.color": "#1e293b",
            "ytick.color": "#1e293b",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#cbd5e1",
            "legend.fontsize": 8.8,
        }
    )


def _temperature_colors(temps: List[float]) -> Dict[float, tuple]:
    """Map sorted temperatures to a crisp cool-to-warm scientific color gradient."""
    sorted_t = sorted(temps)
    n = len(sorted_t)
    cmap = plt.get_cmap("coolwarm")
    if n == 1:
        return {sorted_t[0]: (0.12, 0.35, 0.65, 1.0)}
    # Avoid very pale center of coolwarm by sampling [0.05, 0.95] with slight contrast
    positions = np.linspace(0.05, 0.95, n)
    colors = {}
    for temp, pos in zip(sorted_t, positions):
        r, g, b, a = cmap(pos)
        # Darken slightly near middle for readability on white background
        mid_weight = 1.0 - abs(pos - 0.5) * 2.0
        darken = 1.0 - 0.28 * mid_weight
        colors[temp] = (r * darken, g * darken, b * darken, a)
    return colors


def _add_scientific_grid(ax: plt.Axes) -> None:
    ax.grid(True, which="major", linestyle="-", linewidth=0.65, color="#cbd5e1", alpha=0.85)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.45, color="#e2e8f0", alpha=0.9)
    ax.minorticks_on()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def figure_to_png_bytes(fig: plt.Figure, dpi: int = 300) -> bytes:
    """Serialize a Matplotlib figure to 300 DPI PNG bytes for download."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Graph 1: Stress Relaxation at Different Temperatures
# ---------------------------------------------------------------------------

def plot_isothermal_relaxation(
    df: pd.DataFrame,
    data_source_label: str = "Simulated (Illustrative)",
    material_name: str = "Rigid PVC (uPVC)",
) -> plt.Figure:
    _apply_scientific_style()
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    temps = sorted(df["Temperature_C"].unique().tolist())
    colors = _temperature_colors(temps)

    for temp in temps:
        sub = df[df["Temperature_C"] == temp].sort_values("Time_s")
        ax.plot(
            sub["Time_s"],
            sub["Modulus_MPa"],
            color=colors[temp],
            linewidth=2.1,
            marker="o",
            markersize=3.2,
            markevery=max(len(sub) // 12, 1),
            label=f"{temp:g} °C",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Time, $t$ (s)")
    ax.set_ylabel("Relaxation Modulus, $E(t)$ (MPa)")
    ax.set_title(f"Isothermal Stress Relaxation — {material_name}\n({data_source_label})", pad=10)
    _add_scientific_grid(ax)
    ax.legend(title="Temperature", loc="lower left", ncol=2 if len(temps) > 5 else 1)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Graph 2: Interactive Time-Temperature Superposition Shifting (0% - 100%)
# ---------------------------------------------------------------------------

def plot_tts_shifting(
    df: pd.DataFrame,
    log_aT_map: Dict[float, float],
    t_ref_c: float,
    shift_fraction: float,
    model_label: str,
    show_ghosts: bool = True,
) -> plt.Figure:
    """
    Plot horizontal TTS shifting at a given progress fraction in [0.0, 1.0].
    Preserves the exact shape of every curve:
        t_shifted = t / (10 ** (shift_fraction * log10(a_T)))
    Cold (T < T_ref, log_aT > 0) shifts LEFT; Hot (T > T_ref, log_aT < 0) shifts RIGHT.
    """
    _apply_scientific_style()
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    temps = sorted(df["Temperature_C"].unique().tolist())
    colors = _temperature_colors(temps)

    # Compute fixed x-limits spanning both 0% and 100% shifted positions so the
    # horizontal sliding motion is visually smooth and unmistakable.
    all_t_min = df["Time_s"].min()
    all_t_max = df["Time_s"].max()
    max_pos_shift = max([v for v in log_aT_map.values()] + [0.0])
    min_neg_shift = min([v for v in log_aT_map.values()] + [0.0])
    x_min = all_t_min / (10.0 ** max_pos_shift) * 0.5
    x_max = all_t_max / (10.0 ** min_neg_shift) * 2.0

    for temp in temps:
        sub = df[df["Temperature_C"] == temp].sort_values("Time_s")
        t_orig = sub["Time_s"].to_numpy(dtype=float)
        e_val = sub["Modulus_MPa"].to_numpy(dtype=float)
        log_at = log_aT_map.get(temp, 0.0)
        eff_log_at = shift_fraction * log_at
        t_shifted = t_orig / (10.0 ** eff_log_at)

        is_ref = abs(temp - t_ref_c) < 1e-6
        if show_ghosts and shift_fraction > 0.01 and not is_ref:
            ax.plot(
                t_orig,
                e_val,
                color=colors[temp],
                linewidth=1.0,
                linestyle="--",
                alpha=0.28,
            )

        lbl = (
            f"{temp:g} °C (Ref, $\\log a_T = 0$)"
            if is_ref
            else f"{temp:g} °C ($\\log a_T = {log_at:+.2f}$)"
        )
        ax.plot(
            t_shifted,
            e_val,
            color=colors[temp],
            linewidth=2.8 if is_ref else 2.0,
            marker="s" if is_ref else "o",
            markersize=3.6 if is_ref else 2.8,
            markevery=max(len(sub) // 10, 1),
            label=lbl,
            zorder=5 if is_ref else 3,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_min, x_max)
    ax.set_xlabel("Reduced / Equivalent Time, $t / a_T$ (s)")
    ax.set_ylabel("Relaxation Modulus, $E$ (MPa)")
    ax.set_title(
        f"Time–Temperature Superposition Shifting ({int(round(shift_fraction * 100))}% Applied)\n"
        f"Model: {model_label} | $T_{{ref}} = {t_ref_c:g}$ °C",
        pad=10,
    )
    _add_scientific_grid(ax)
    ax.legend(title="Isothermal Curves", loc="lower left", fontsize=8.4)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Graph 3: Master Curve (Experimental, TTS-Shifted & Extrapolated Ranges)
# ---------------------------------------------------------------------------

def plot_master_curve(
    mc: MasterCurveResult,
    extrapolate_max_s: float = 50.0 * 365.25 * 86400.0,
    min_acceptable_modulus_mpa: Optional[float] = None,
    data_source_label: str = "Simulated (Illustrative)",
) -> plt.Figure:
    _apply_scientific_style()
    fig, ax = plt.subplots(figsize=(8.8, 5.4))

    temps = sorted(mc.shifted_df["Temperature_C"].unique().tolist())
    colors = _temperature_colors(temps)

    # Shaded regions: original experimental range & extrapolated prediction range
    t_plot_max = max(mc.master_max_t * 2.0, extrapolate_max_s)
    ax.axvspan(
        mc.orig_exp_min_t,
        mc.orig_exp_max_t,
        color="#dbeafe",
        alpha=0.45,
        label="Original experimental window",
        zorder=0,
    )
    if t_plot_max > mc.master_max_t:
        ax.axvspan(
            mc.master_max_t,
            t_plot_max,
            color="#fef3c7",
            alpha=0.45,
            label="Extrapolated prediction range",
            zorder=0,
        )

    # Individual shifted curves
    for temp in temps:
        sub = mc.shifted_df[mc.shifted_df["Temperature_C"] == temp].sort_values("Reduced_Time_s")
        ax.scatter(
            sub["Reduced_Time_s"],
            sub["Modulus_MPa"],
            color=colors[temp],
            s=18,
            alpha=0.78,
            edgecolors="none",
            label=f"{temp:g} °C (shifted)",
            zorder=3,
        )

    # Fitted master curve within shifted data range (solid)
    t_fit_in = np.geomspace(mc.master_min_t, mc.master_max_t, 250)
    e_fit_in = prony_modulus(t_fit_in, mc.prony_e_inf, mc.prony_e_i, mc.prony_tau_i)
    ax.plot(
        t_fit_in,
        e_fit_in,
        color="#0f172a",
        linewidth=2.3,
        label="Fitted Prony master curve",
        zorder=5,
    )

    # Extrapolated master curve (dashed)
    if t_plot_max > mc.master_max_t:
        t_fit_ext = np.geomspace(mc.master_max_t, t_plot_max, 180)
        e_fit_ext = prony_modulus(t_fit_ext, mc.prony_e_inf, mc.prony_e_i, mc.prony_tau_i)
        ax.plot(
            t_fit_ext,
            e_fit_ext,
            color="#0f172a",
            linewidth=2.0,
            linestyle="--",
            label="Extrapolated master curve",
            zorder=5,
        )

    if min_acceptable_modulus_mpa is not None and min_acceptable_modulus_mpa > 0:
        ax.axhline(
            min_acceptable_modulus_mpa,
            color="#dc2626",
            linestyle="-.",
            linewidth=1.3,
            alpha=0.85,
            label=f"Min. acceptable modulus ({min_acceptable_modulus_mpa:g} MPa)",
            zorder=4,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(mc.master_min_t * 0.5, t_plot_max)
    ax.set_xlabel(f"Equivalent Reduced Time, $t / a_T$ at $T_{{ref}} = {mc.anchor_temp_c:g}$ °C (s)")
    ax.set_ylabel("Relaxation Modulus, $E(t/a_T)$ (MPa)")
    ax.set_title(
        f"Master Curve at $T_{{ref}} = {mc.anchor_temp_c:g}$ °C ({data_source_label})\n"
        f"Prony Fit: $R^2 = {mc.r2_log_e:.4f}$, RMSE = {mc.rmse_mpa:.2f} MPa",
        pad=10,
    )
    _add_scientific_grid(ax)
    ax.legend(loc="lower left", fontsize=8.0, ncol=2)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Graph 4: Shift Factor log10(aT) vs Temperature
# ---------------------------------------------------------------------------

def plot_shift_factors(
    temps_c: np.ndarray,
    opt_log_aT: np.ndarray,
    t_ref_c: float,
    tg_c: float,
    fit_res: ShiftModelFitResult,
) -> plt.Figure:
    _apply_scientific_style()
    fig, ax = plt.subplots(figsize=(8.2, 5.0))

    t_min = float(np.min(temps_c)) - 5.0
    t_max = float(np.max(temps_c)) + 5.0
    t_dense = np.linspace(t_min, t_max, 200)

    y_arrh = arrhenius_log10_aT(t_dense, t_ref_c, fit_res.arrhenius_ea_kj_mol)
    y_wlf, _ = wlf_log10_aT(t_dense, t_ref_c, fit_res.wlf_c1, fit_res.wlf_c2)

    ax.plot(
        t_dense,
        y_arrh,
        color="#2563eb",
        linewidth=2.1,
        label=(
            f"Arrhenius fit ($E_a = {fit_res.arrhenius_ea_kj_mol:.1f}$ kJ/mol, "
            f"$R^2 = {fit_res.arrhenius_r2:.4f}$)"
        ),
    )
    ax.plot(
        t_dense,
        y_wlf,
        color="#d97706",
        linewidth=2.1,
        linestyle="--",
        label=(
            f"WLF fit ($C_1 = {fit_res.wlf_c1:.2f}$, $C_2 = {fit_res.wlf_c2:.1f}$ K, "
            f"$R^2 = {fit_res.wlf_r2:.4f}$)"
        ),
    )
    ax.scatter(
        temps_c,
        opt_log_aT,
        color="#0f172a",
        s=55,
        zorder=5,
        label="Numerically optimized $\\log_{10}(a_T)$",
    )

    ax.axhline(0.0, color="#64748b", linewidth=0.9, linestyle=":")
    ax.axvline(t_ref_c, color="#0d9488", linewidth=1.1, linestyle=":", label=f"$T_{{ref}} = {t_ref_c:g}$ °C")
    if t_min <= tg_c <= t_max + 15.0:
        ax.axvline(tg_c, color="#dc2626", linewidth=1.1, linestyle="-.", alpha=0.8, label=f"$T_g = {tg_c:g}$ °C")

    ax.set_xlabel("Temperature, $T$ (°C)")
    ax.set_ylabel("Horizontal Shift Factor, $\\log_{10}(a_T)$")
    ax.set_title(f"Temperature Dependence of Shift Factor ($T_{{ref}} = {t_ref_c:g}$ °C)", pad=10)
    _add_scientific_grid(ax)
    ax.legend(loc="upper right", fontsize=8.4)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Graph 5: Long-Term Performance Prediction
# ---------------------------------------------------------------------------

def plot_long_term_prediction(
    mc: MasterCurveResult,
    min_acceptable_modulus_mpa: float,
    time_to_threshold_s: Optional[float],
) -> plt.Figure:
    _apply_scientific_style()
    fig, ax = plt.subplots(figsize=(8.8, 5.2))

    t_start = max(mc.master_min_t, 1.0)
    t_50y = 50.0 * 365.25 * 86400.0
    t_end = max(t_50y * 1.5, mc.master_max_t * 2.0)

    # Shaded extrapolated region
    if t_end > mc.master_max_t:
        ax.axvspan(
            mc.master_max_t,
            t_end,
            color="#fef3c7",
            alpha=0.45,
            label="Extrapolated region (higher uncertainty)",
            zorder=0,
        )

    # Split solid (supported by shifted data) vs dashed (extrapolated)
    t_in = np.geomspace(t_start, min(mc.master_max_t, t_end), 200)
    e_in = prony_modulus(t_in, mc.prony_e_inf, mc.prony_e_i, mc.prony_tau_i)
    ax.plot(t_in, e_in, color="#1d4ed8", linewidth=2.4, label="Master curve (TTS-supported)")

    if t_end > mc.master_max_t:
        t_ext = np.geomspace(mc.master_max_t, t_end, 200)
        e_ext = prony_modulus(t_ext, mc.prony_e_inf, mc.prony_e_i, mc.prony_tau_i)
        ax.plot(t_ext, e_ext, color="#1d4ed8", linewidth=2.2, linestyle="--", label="Master curve (extrapolated)")

    # Horizon markers
    horizon_t = [sec for _, sec in SERVICE_HORIZONS]
    horizon_e = prony_modulus(np.array(horizon_t), mc.prony_e_inf, mc.prony_e_i, mc.prony_tau_i)
    ax.scatter(horizon_t, horizon_e, color="#0f172a", s=38, zorder=5, label="Service horizon milestones")

    for (lbl, sec), ev in zip(SERVICE_HORIZONS, horizon_e):
        short_lbl = lbl.replace(" (30 d)", "")
        ax.annotate(
            short_lbl,
            xy=(sec, ev),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
            color="#334155",
        )

    # Threshold line
    ax.axhline(
        min_acceptable_modulus_mpa,
        color="#dc2626",
        linestyle="-.",
        linewidth=1.5,
        label=f"Min. acceptable modulus ({min_acceptable_modulus_mpa:g} MPa)",
    )

    if time_to_threshold_s is not None and t_start <= time_to_threshold_s <= t_end:
        ax.scatter(
            [time_to_threshold_s],
            [min_acceptable_modulus_mpa],
            color="#dc2626",
            s=85,
            marker="D",
            zorder=6,
            label="Estimated threshold crossing",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(t_start, t_end)
    ax.set_xlabel(f"Service Time at $T_{{ref}} = {mc.anchor_temp_c:g}$ °C (s)")
    ax.set_ylabel("Predicted Relaxation Modulus, $E(t)$ (MPa)")
    ax.set_title("Long-Term Modulus Prediction & Stiffness Threshold Analysis", pad=10)
    _add_scientific_grid(ax)
    ax.legend(loc="lower left", fontsize=8.2)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Graph 6: Physical Aging Comparison Below Tg
# ---------------------------------------------------------------------------

def plot_physical_aging(
    aging_df: pd.DataFrame,
    aging_temp_c: float,
    fresh_label: str,
    aged_label: str,
    mu: float,
) -> plt.Figure:
    _apply_scientific_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7))

    t = aging_df["Time_s"]

    # Panel 1: Relaxation Modulus E(t)
    ax1.plot(t, aging_df["E_ConvTTS_Unaged_MPa"], color="#94a3b8", linestyle=":", linewidth=1.8, label="Conventional TTS (no aging)")
    ax1.plot(t, aging_df["E_Fresh_MPa"], color="#2563eb", linewidth=2.2, label=f"Freshly manufactured ({fresh_label})")
    ax1.plot(t, aging_df["E_Aged_MPa"], color="#dc2626", linewidth=2.2, linestyle="--", label=f"Physically aged ({aged_label})")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Loading Time, $t$ (s)")
    ax1.set_ylabel("Relaxation Modulus, $E(t)$ (MPa)")
    ax1.set_title("Slower Molecular Relaxation with Aging")
    _add_scientific_grid(ax1)
    ax1.legend(loc="lower left", fontsize=8.2)

    # Panel 2: Quasi-Elastic Creep Compliance D(t) ~ 1/E(t)
    ax2.plot(t, aging_df["D_ConvTTS_1_per_GPa"], color="#94a3b8", linestyle=":", linewidth=1.8, label="Conventional TTS (no aging)")
    ax2.plot(t, aging_df["D_Fresh_1_per_GPa"], color="#2563eb", linewidth=2.2, label=f"Freshly manufactured ({fresh_label})")
    ax2.plot(t, aging_df["D_Aged_1_per_GPa"], color="#dc2626", linewidth=2.2, linestyle="--", label=f"Physically aged ({aged_label})")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Loading Time, $t$ (s)")
    ax2.set_ylabel("Quasi-Elastic Creep Compliance, $D(t) \\approx 1/E(t)$ (GPa$^{-1}$)")
    ax2.set_title("Reduced Creep Compliance with Aging")
    _add_scientific_grid(ax2)
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.suptitle(
        f"Physical Aging Below $T_g$ at $T = {aging_temp_c:g}$ °C (Struik Aging Rate $\\mu = {mu:.2f}$ — Illustrative)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig
