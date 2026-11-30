"""
Core scientific engine for Time-Temperature Superposition (TTS)
and Polymer Lifetime Prediction.

All default material presets are ILLUSTRATIVE parameters for educational
and university Materials Engineering demonstrations, not experimentally
validated design allowables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares, minimize, minimize_scalar, nnls

R_GAS = 8.314462618  # J / (mol * K)
LN10 = np.log(10.0)


@dataclass
class PolymerPreset:
    name: str
    description: str
    tg_c: float
    t_ref_c: float
    test_temps_c: List[float]
    e0_mpa: float
    e_inf_fraction: float  # E_inf / E0 (prevents artificial terminal flow for glassy/entangled solids)
    ea_kj_mol: float
    wlf_c1: float
    wlf_c2: float
    prony_log_tau_ref: List[float]
    prony_weights: List[float]  # Normalized weights summing to (1 - e_inf_fraction)
    default_min_modulus_mpa: float
    aging_mu: float
    is_illustrative: bool = True


# Illustrative presets (clearly labeled as illustrative, NOT experimentally certified values)
POLYMER_PRESETS: Dict[str, PolymerPreset] = {
    "Rigid PVC (uPVC)": PolymerPreset(
        name="Rigid PVC (uPVC)",
        description=(
            "Illustrative rigid unplasticized polyvinyl chloride (uPVC) model "
            "representing sub-Tg glassy-to-leathery viscoelastic stress relaxation."
        ),
        tg_c=80.0,
        t_ref_c=40.0,
        test_temps_c=[25.0, 40.0, 50.0, 60.0, 70.0],
        e0_mpa=3000.0,
        e_inf_fraction=0.22,
        ea_kj_mol=180.0,
        wlf_c1=17.44,
        wlf_c2=51.6,
        prony_log_tau_ref=[0.8, 1.8, 2.8, 3.8, 4.8, 5.8, 6.8, 7.8, 8.8, 9.8],
        prony_weights=[0.04, 0.055, 0.07, 0.085, 0.10, 0.11, 0.105, 0.09, 0.07, 0.055],
        default_min_modulus_mpa=1500.0,
        aging_mu=0.85,
    ),
    "PMMA (Acrylic)": PolymerPreset(
        name="PMMA (Acrylic)",
        description=(
            "Illustrative poly(methyl methacrylate) model with higher Tg and "
            "stiffer sub-Tg glassy response."
        ),
        tg_c=105.0,
        t_ref_c=60.0,
        test_temps_c=[40.0, 60.0, 75.0, 85.0, 95.0],
        e0_mpa=3200.0,
        e_inf_fraction=0.25,
        ea_kj_mol=200.0,
        wlf_c1=17.44,
        wlf_c2=51.6,
        prony_log_tau_ref=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        prony_weights=[0.035, 0.05, 0.065, 0.08, 0.095, 0.105, 0.105, 0.09, 0.07, 0.055],
        default_min_modulus_mpa=1800.0,
        aging_mu=0.80,
    ),
    "Polycarbonate (PC)": PolymerPreset(
        name="Polycarbonate (PC)",
        description=(
            "Illustrative amorphous polycarbonate model with elevated glass "
            "transition temperature and broad relaxation spectrum."
        ),
        tg_c=145.0,
        t_ref_c=80.0,
        test_temps_c=[50.0, 80.0, 100.0, 115.0, 130.0],
        e0_mpa=2400.0,
        e_inf_fraction=0.28,
        ea_kj_mol=170.0,
        wlf_c1=17.44,
        wlf_c2=51.6,
        prony_log_tau_ref=[0.9, 1.9, 2.9, 3.9, 4.9, 5.9, 6.9, 7.9, 8.9, 9.9],
        prony_weights=[0.035, 0.05, 0.065, 0.08, 0.09, 0.10, 0.10, 0.085, 0.065, 0.05],
        default_min_modulus_mpa=1200.0,
        aging_mu=0.75,
    ),
    "HDPE (Semi-Crystalline)": PolymerPreset(
        name="HDPE (Semi-Crystalline)",
        description=(
            "Illustrative high-density polyethylene model. Note: semi-crystalline "
            "polymers often exhibit thermorheological complexity."
        ),
        tg_c=-110.0,
        t_ref_c=23.0,
        test_temps_c=[10.0, 23.0, 35.0, 50.0, 65.0],
        e0_mpa=1100.0,
        e_inf_fraction=0.18,
        ea_kj_mol=110.0,
        wlf_c1=16.0,
        wlf_c2=60.0,
        prony_log_tau_ref=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5],
        prony_weights=[0.06, 0.08, 0.095, 0.105, 0.11, 0.105, 0.09, 0.075, 0.055, 0.045],
        default_min_modulus_mpa=450.0,
        aging_mu=0.50,
    ),
}


@dataclass
class SimulationConfig:
    material: str = "Rigid PVC (uPVC)"
    tg_c: float = 80.0
    t_ref_c: float = 40.0
    test_temps_c: List[float] = field(default_factory=lambda: [25.0, 40.0, 50.0, 60.0, 70.0])
    applied_strain_pct: float = 0.1  # 0.1% -> 0.001
    e0_mpa: float = 3000.0
    e_inf_fraction: float = 0.22
    duration_s: float = 3600.0
    n_points: int = 80
    shift_model: str = "Arrhenius"  # "Arrhenius" or "WLF"
    ea_kj_mol: float = 180.0
    wlf_c1: float = 17.44
    wlf_c2: float = 51.6
    min_acceptable_modulus_mpa: float = 1500.0
    noise_level_pct: float = 0.0  # Optional measurement noise for realism


# ---------------------------------------------------------------------------
# Shift factor equations
# Convention:
#   a_T = tau(T) / tau(T_ref)
#   t_reduced = t / a_T
#   T < T_ref  => a_T > 1  => log10(a_T) > 0 => shifts LEFT
#   T == T_ref => a_T == 1 => log10(a_T) == 0 => stationary
#   T > T_ref  => a_T < 1  => log10(a_T) < 0 => shifts RIGHT
# ---------------------------------------------------------------------------

def arrhenius_log10_aT(temp_c: np.ndarray | float, t_ref_c: float, ea_kj_mol: float) -> np.ndarray:
    """Compute log10(a_T) via the Arrhenius relation."""
    t_k = np.asarray(temp_c, dtype=float) + 273.15
    t_ref_k = float(t_ref_c) + 273.15
    ea_j = float(ea_kj_mol) * 1000.0
    return (ea_j / (LN10 * R_GAS)) * (1.0 / t_k - 1.0 / t_ref_k)


def wlf_log10_aT(
    temp_c: np.ndarray | float, t_ref_c: float, c1: float, c2: float
) -> Tuple[np.ndarray, bool]:
    """
    Compute log10(a_T) via the Williams-Landel-Ferry (WLF) equation:
        log10(a_T) = -C1 * (T - T_ref) / (C2 + (T - T_ref))

    Returns (log10_aT_array, has_singularity_warning).
    """
    t = np.asarray(temp_c, dtype=float)
    dt = t - float(t_ref_c)
    denom = float(c2) + dt
    has_singularity = bool(np.any(denom <= 1.0))
    safe_denom = np.where(denom <= 1.0, np.nan, denom)
    log_at = (-float(c1) * dt) / safe_denom
    return log_at, has_singularity


def compute_theoretical_log10_aT(
    temp_c: np.ndarray | float,
    t_ref_c: float,
    model: str,
    ea_kj_mol: float,
    wlf_c1: float,
    wlf_c2: float,
) -> Tuple[np.ndarray, Optional[str]]:
    """Compute theoretical log10(a_T) and return an optional validity warning."""
    if model == "Arrhenius":
        return arrhenius_log10_aT(temp_c, t_ref_c, ea_kj_mol), None

    log_at, has_sing = wlf_log10_aT(temp_c, t_ref_c, wlf_c1, wlf_c2)
    warn = None
    if has_sing:
        warn = (
            "WLF singularity encountered (C2 + T - T_ref <= 1 K). "
            "Some temperatures fall at or below the Vogel temperature; "
            "WLF is classically intended for T >= Tg."
        )
    return log_at, warn


# ---------------------------------------------------------------------------
# Generalized Maxwell / Prony series stress relaxation simulation
# ---------------------------------------------------------------------------

def get_prony_parameters(config: SimulationConfig) -> Tuple[float, np.ndarray, np.ndarray]:
    """Return (E_inf, E_i_array, tau_i_ref_array) for the configured polymer."""
    preset = POLYMER_PRESETS.get(config.material, POLYMER_PRESETS["Rigid PVC (uPVC)"])
    weights = np.asarray(preset.prony_weights, dtype=float)
    weights = weights / np.sum(weights)
    e_inf = config.e0_mpa * config.e_inf_fraction
    e_relax_total = config.e0_mpa - e_inf
    e_i = e_relax_total * weights
    tau_i_ref = np.power(10.0, np.asarray(preset.prony_log_tau_ref, dtype=float))
    return float(e_inf), e_i, tau_i_ref


def prony_modulus(
    t: np.ndarray, e_inf: float, e_i: np.ndarray, tau_i: np.ndarray
) -> np.ndarray:
    """Evaluate E(t) = E_inf + sum_i E_i * exp(-t / tau_i)."""
    t_arr = np.asarray(t, dtype=float)
    # Broadcast (N_time, 1) / (1, N_prony)
    ratio = t_arr[:, None] / tau_i[None, :]
    # Clip exponent argument for numerical safety
    exp_terms = np.exp(-np.clip(ratio, 0.0, 700.0))
    return e_inf + exp_terms @ e_i


def simulate_relaxation_dataset(
    config: SimulationConfig, seed: int = 42
) -> Tuple[pd.DataFrame, Dict[float, float], Optional[str]]:
    """
    Generate simulated isothermal stress relaxation curves at all testing temperatures.

    Returns:
        df: DataFrame with columns Temperature_C, Time_s, Modulus_MPa, Stress_MPa, Strain
        true_log_aT: dict mapping temperature_C -> theoretical log10(a_T)
        warning_msg: optional warning string (e.g., WLF singularity)
    """
    e_inf, e_i, tau_i_ref = get_prony_parameters(config)
    t_grid = np.geomspace(1.0, max(float(config.duration_s), 10.0), int(config.n_points))
    strain = float(config.applied_strain_pct) / 100.0
    rng = np.random.default_rng(seed)

    temps = sorted(set(float(x) for x in config.test_temps_c))
    log_aT_vals, warn_msg = compute_theoretical_log10_aT(
        np.array(temps),
        config.t_ref_c,
        config.shift_model,
        config.ea_kj_mol,
        config.wlf_c1,
        config.wlf_c2,
    )

    rows = []
    true_log_aT: Dict[float, float] = {}
    for temp, log_at in zip(temps, log_aT_vals):
        if np.isnan(log_at):
            continue
        a_t = 10.0 ** float(log_at)
        true_log_aT[temp] = float(log_at)
        # a_T = tau(T) / tau(T_ref) => tau(T) = a_T * tau(T_ref)
        tau_t = tau_i_ref * a_t
        e_t = prony_modulus(t_grid, e_inf, e_i, tau_t)
        if config.noise_level_pct > 0.0:
            noise = rng.normal(0.0, config.noise_level_pct / 100.0, size=e_t.shape)
            e_t = np.clip(e_t * (1.0 + noise), 1e-3, None)
        stress_t = e_t * strain
        for ti, ei, si in zip(t_grid, e_t, stress_t):
            rows.append(
                {
                    "Temperature_C": temp,
                    "Time_s": float(ti),
                    "Modulus_MPa": float(ei),
                    "Stress_MPa": float(si),
                    "Strain": strain,
                }
            )

    df = pd.DataFrame(rows)
    return df, true_log_aT, warn_msg


# ---------------------------------------------------------------------------
# Experimental CSV validation & parsing
# ---------------------------------------------------------------------------

REQUIRED_CSV_COLUMNS = ["Temperature_C", "Time_s", "Stress_MPa", "Strain"]


def validate_and_load_csv(df_raw: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], List[str], List[str]]:
    """
    Validate user-uploaded experimental CSV and compute Modulus_MPa = Stress_MPa / Strain.

    Returns:
        (cleaned_df or None, errors, warnings)
    """
    errors: List[str] = []
    warnings: List[str] = []

    if df_raw is None or df_raw.empty:
        return None, ["Uploaded CSV file is empty."], []

    # Strip whitespace from column headers
    df = df_raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing = [col for col in REQUIRED_CSV_COLUMNS if col not in df.columns]
    if missing:
        errors.append(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(REQUIRED_CSV_COLUMNS)}."
        )
        return None, errors, warnings

    # Convert to numeric
    for col in REQUIRED_CSV_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    n_before = len(df)
    df = df.dropna(subset=REQUIRED_CSV_COLUMNS).copy()
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        warnings.append(f"Dropped {n_dropped} row(s) containing non-numeric or missing values.")

    if df.empty:
        return None, ["No valid numeric rows remain after cleaning."], warnings

    # Validate positivity
    bad_time = (df["Time_s"] <= 0).sum()
    bad_strain = (df["Strain"] <= 0).sum()
    bad_stress = (df["Stress_MPa"] <= 0).sum()
    if bad_time > 0 or bad_strain > 0 or bad_stress > 0:
        warnings.append(
            f"Removed invalid non-positive entries (Time<=0: {bad_time}, "
            f"Strain<=0: {bad_strain}, Stress<=0: {bad_stress})."
        )
        df = df[(df["Time_s"] > 0) & (df["Strain"] > 0) & (df["Stress_MPa"] > 0)].copy()

    if df.empty:
        return None, ["No valid positive data rows remain after filtering."], warnings

    # Compute relaxation modulus E(t) = sigma(t) / epsilon
    df["Modulus_MPa"] = df["Stress_MPa"] / df["Strain"]

    # Check if Strain looks like percent (> 0.5)
    if df["Strain"].median() > 0.2:
        warnings.append(
            "Median Strain > 0.2. Ensure Strain is entered as a dimensionless ratio "
            "(e.g., 0.001 for 0.1%), not a percentage."
        )

    # Sort by temperature and time
    df = df.sort_values(["Temperature_C", "Time_s"]).reset_index(drop=True)

    unique_temps = df["Temperature_C"].unique()
    if len(unique_temps) < 2:
        warnings.append(
            "Only one unique temperature detected. At least two temperatures are "
            "required to construct a Time-Temperature Superposition master curve."
        )

    for temp, grp in df.groupby("Temperature_C"):
        if len(grp) < 4:
            warnings.append(f"Temperature {temp:g}°C has only {len(grp)} data point(s).")

    return df, errors, warnings


# ---------------------------------------------------------------------------
# Numerical Optimization of Shift Factors & Master Curve Construction
# ---------------------------------------------------------------------------

def _pairwise_overlap_error(
    shift_b: float,
    log_t_a: np.ndarray,
    log_e_a: np.ndarray,
    log_t_b: np.ndarray,
    log_e_b: np.ndarray,
    min_overlap_decades: float = 0.08,
) -> Tuple[float, float, int]:
    """
    Evaluate squared error in log10(E) over the overlapping reduced log-time region
    between already-positioned curve A and curve B shifted by shift_b (x_b = log_t_b - shift_b).

    Returns (mse, overlap_decades, n_overlap_points).
    """
    x_b = log_t_b - shift_b
    ov_min = max(log_t_a[0], x_b[0])
    ov_max = min(log_t_a[-1], x_b[-1])
    overlap_width = ov_max - ov_min
    if overlap_width < min_overlap_decades:
        # Smooth penalty pulling curves toward modulus-matched overlap
        # Match mean log_E if possible
        return 1e4 + abs(shift_b) * 0.1, 0.0, 0

    # Sample common grid in overlap region
    mask_a = (log_t_a >= ov_min) & (log_t_a <= ov_max)
    mask_b = (x_b >= ov_min) & (x_b <= ov_max)
    n_pts = int(mask_a.sum() + mask_b.sum())
    if n_pts < 3:
        return 1e4, overlap_width, n_pts

    grid = np.linspace(ov_min, ov_max, 40)
    ea_interp = np.interp(grid, log_t_a, log_e_a)
    eb_interp = np.interp(grid, x_b, log_e_b)
    diff = ea_interp - eb_interp
    return float(np.mean(diff ** 2)), float(overlap_width), n_pts


def _estimate_initial_shift(
    log_t_a: np.ndarray,
    log_e_a: np.ndarray,
    log_t_b: np.ndarray,
    log_e_b: np.ndarray,
    expect_hotter_b: bool,
) -> float:
    """
    Estimate initial horizontal shift s_b = log10(a_T_b) - log10(a_T_a)
    by scanning candidate shifts across [-6, 6] decades.
    """
    if expect_hotter_b:
        candidates = np.linspace(-5.0, 0.5, 111)
    else:
        candidates = np.linspace(-0.5, 5.0, 111)

    best_s = 0.0
    best_err = np.inf
    for s in candidates:
        err, width, _ = _pairwise_overlap_error(s, log_t_a, log_e_a, log_t_b, log_e_b)
        if err < best_err:
            best_err = err
            best_s = float(s)

    # Refine locally with bounded scalar optimization
    res = minimize_scalar(
        lambda s: _pairwise_overlap_error(s, log_t_a, log_e_a, log_t_b, log_e_b)[0],
        bounds=(best_s - 0.6, best_s + 0.6),
        method="bounded",
    )
    return float(res.x) if res.success and res.fun < best_err else best_s


@dataclass
class MasterCurveResult:
    t_ref_c: float
    anchor_temp_c: float
    optimized_log_aT: Dict[float, float]
    shifted_df: pd.DataFrame
    prony_e_inf: float
    prony_e_i: np.ndarray
    prony_tau_i: np.ndarray
    rmse_log_e: float
    rmse_mpa: float
    r2_log_e: float
    min_overlap_decades: float
    superimposable: bool
    warnings: List[str]
    orig_exp_min_t: float
    orig_exp_max_t: float
    master_min_t: float
    master_max_t: float


def fit_prony_master_curve(
    t_reduced: np.ndarray, modulus_mpa: np.ndarray, n_terms: int = 18
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Fit a generalized Maxwell Prony series:
        E(t_r) = E_inf + sum_{i=1}^{n_terms} E_i * exp(-t_r / tau_i)
    using relative-weighted non-negative least squares (NNLS) with gentle
    smoothness regularization. Does NOT force E_inf = 0 (no artificial terminal flow).
    """
    t_r = np.asarray(t_reduced, dtype=float)
    e_val = np.asarray(modulus_mpa, dtype=float)

    log_tmin = np.log10(np.min(t_r))
    log_tmax = np.log10(np.max(t_r))
    # Span relaxation times slightly beyond observed shifted window for smooth tails
    tau_grid = np.geomspace(10.0 ** (log_tmin - 0.5), 10.0 ** (log_tmax + 1.0), n_terms)

    # Build design matrix A: first column is 1 (for E_inf), remaining columns are exp(-t / tau_i)
    n_data = len(t_r)
    A = np.empty((n_data, n_terms + 1), dtype=float)
    A[:, 0] = 1.0
    ratio = t_r[:, None] / tau_grid[None, :]
    A[:, 1:] = np.exp(-np.clip(ratio, 0.0, 700.0))

    # Weight each row by 1 / E_val so relative errors (log-space) are balanced
    w = 1.0 / np.maximum(e_val, 1e-6)
    A_w = A * w[:, None]
    b_w = e_val * w

    # Gentle L2 regularization on Prony amplitudes (normalized by scale) to prevent spikes
    reg_lambda = 1e-4 / np.maximum(np.mean(e_val), 1.0)
    reg_matrix = np.zeros((n_terms, n_terms + 1), dtype=float)
    for j in range(n_terms):
        reg_matrix[j, j + 1] = reg_lambda
    reg_rhs = np.zeros(n_terms, dtype=float)

    A_aug = np.vstack([A_w, reg_matrix])
    b_aug = np.concatenate([b_w, reg_rhs])

    coeffs, _ = nnls(A_aug, b_aug)
    e_inf = float(coeffs[0])
    e_i = coeffs[1:]
    return e_inf, e_i, tau_grid


def optimize_master_curve(
    df: pd.DataFrame, t_ref_c: float
) -> MasterCurveResult:
    """
    Numerically determine horizontal shift factors log10(a_T) from overlapping
    isothermal stress relaxation curves and fit a continuous Prony master curve.
    """
    warnings: List[str] = []
    temps = sorted(df["Temperature_C"].unique().tolist())

    # Prepare per-temperature arrays (log10(t), log10(E))
    curves: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}
    for temp in temps:
        sub = df[df["Temperature_C"] == temp].sort_values("Time_s")
        # Average duplicate times if any
        sub = sub.groupby("Time_s", as_index=False)["Modulus_MPa"].mean()
        curves[temp] = (
            np.log10(sub["Time_s"].to_numpy(dtype=float)),
            np.log10(sub["Modulus_MPa"].to_numpy(dtype=float)),
        )

    # Choose anchor temperature closest to t_ref_c
    anchor_temp = min(temps, key=lambda x: abs(x - t_ref_c))
    if abs(anchor_temp - t_ref_c) > 1e-6:
        warnings.append(
            f"Selected reference temperature ({t_ref_c:g}°C) is not directly in the dataset; "
            f"numerical optimization is anchored at the nearest measured temperature ({anchor_temp:g}°C)."
        )

    anchor_idx = temps.index(anchor_temp)
    shifts: Dict[float, float] = {anchor_temp: 0.0}

    # Sequential pairwise initialization outward from anchor_idx
    # Hotter temperatures (index > anchor_idx)
    for idx in range(anchor_idx + 1, len(temps)):
        t_prev = temps[idx - 1]
        t_curr = temps[idx]
        lt_prev, le_prev = curves[t_prev]
        lt_curr, le_curr = curves[t_curr]
        rel_shift = _estimate_initial_shift(
            lt_prev - shifts[t_prev], le_prev, lt_curr, le_curr, expect_hotter_b=True
        )
        shifts[t_curr] = rel_shift

    # Colder temperatures (index < anchor_idx)
    for idx in range(anchor_idx - 1, -1, -1):
        t_next = temps[idx + 1]
        t_curr = temps[idx]
        lt_next, le_next = curves[t_next]
        lt_curr, le_curr = curves[t_curr]
        rel_shift = _estimate_initial_shift(
            lt_next - shifts[t_next], le_next, lt_curr, le_curr, expect_hotter_b=False
        )
        shifts[t_curr] = rel_shift

    # Global joint refinement of all non-anchor shifts using pairwise overlap residuals
    free_temps = [t for t in temps if t != anchor_temp]
    if len(free_temps) >= 1:
        x0 = np.array([shifts[t] for t in free_temps], dtype=float)

        def global_objective(vec: np.ndarray) -> float:
            s_map = {anchor_temp: 0.0}
            for t_val, s_val in zip(free_temps, vec):
                s_map[t_val] = float(s_val)
            total_err = 0.0
            pair_count = 0
            for i in range(len(temps)):
                for j in range(i + 1, len(temps)):
                    ti, tj = temps[i], temps[j]
                    lt_i, le_i = curves[ti]
                    lt_j, le_j = curves[tj]
                    err, width, _ = _pairwise_overlap_error(
                        s_map[tj], lt_i - s_map[ti], le_i, lt_j, le_j, min_overlap_decades=0.05
                    )
                    if width >= 0.05:
                        total_err += err
                        pair_count += 1
                    elif j == i + 1:
                        # Adjacent curves should overlap if possible
                        total_err += err
                        pair_count += 1
            return total_err / max(pair_count, 1)

        res = minimize(global_objective, x0, method="Nelder-Mead", options={"maxiter": 2000})
        if res.success or res.fun < global_objective(x0):
            for t_val, s_val in zip(free_temps, res.x):
                shifts[t_val] = float(s_val)

    # Check adjacent overlap widths
    adj_overlaps = []
    for i in range(len(temps) - 1):
        ti, tj = temps[i], temps[i + 1]
        lt_i, le_i = curves[ti]
        lt_j, le_j = curves[tj]
        _, width, _ = _pairwise_overlap_error(
            shifts[tj], lt_i - shifts[ti], le_i, lt_j, le_j, min_overlap_decades=0.0
        )
        adj_overlaps.append(width)
        if width < 0.10:
            warnings.append(
                f"Insufficient horizontal overlap ({width:.2f} decades) between "
                f"{ti:g}°C and {tj:g}°C; shift factor determination may be uncertain."
            )

    min_overlap = float(min(adj_overlaps)) if adj_overlaps else 0.0

    # Build shifted dataframe
    shifted_df = df.copy()
    shifted_df["log10_aT"] = shifted_df["Temperature_C"].map(shifts)
    shifted_df["aT"] = np.power(10.0, shifted_df["log10_aT"])
    shifted_df["Reduced_Time_s"] = shifted_df["Time_s"] / shifted_df["aT"]

    # Fit Prony master curve
    e_inf, e_i, tau_i = fit_prony_master_curve(
        shifted_df["Reduced_Time_s"].to_numpy(dtype=float),
        shifted_df["Modulus_MPa"].to_numpy(dtype=float),
        n_terms=18,
    )

    pred_e = prony_modulus(shifted_df["Reduced_Time_s"].to_numpy(dtype=float), e_inf, e_i, tau_i)
    shifted_df["Master_Fit_MPa"] = pred_e

    actual_e = shifted_df["Modulus_MPa"].to_numpy(dtype=float)
    log_actual = np.log10(np.maximum(actual_e, 1e-9))
    log_pred = np.log10(np.maximum(pred_e, 1e-9))

    rmse_log_e = float(np.sqrt(np.mean((log_actual - log_pred) ** 2)))
    rmse_mpa = float(np.sqrt(np.mean((actual_e - pred_e) ** 2)))
    ss_res = float(np.sum((log_actual - log_pred) ** 2))
    ss_tot = float(np.sum((log_actual - np.mean(log_actual)) ** 2))
    r2_log_e = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 1.0

    superimposable = True
    if rmse_log_e > 0.03 or r2_log_e < 0.98:
        superimposable = False
        warnings.append(
            f"Master curve superposition error is elevated (RMSE_logE = {rmse_log_e:.4f}, "
            f"R² = {r2_log_e:.4f}). The curves may not be thermorheologically simple, "
            "may require vertical shifting, or may contain physical aging / experimental noise."
        )
    if min_overlap < 0.08 and len(temps) > 1:
        superimposable = False

    return MasterCurveResult(
        t_ref_c=float(t_ref_c),
        anchor_temp_c=float(anchor_temp),
        optimized_log_aT=shifts,
        shifted_df=shifted_df,
        prony_e_inf=e_inf,
        prony_e_i=e_i,
        prony_tau_i=tau_i,
        rmse_log_e=rmse_log_e,
        rmse_mpa=rmse_mpa,
        r2_log_e=r2_log_e,
        min_overlap_decades=min_overlap,
        superimposable=superimposable,
        warnings=warnings,
        orig_exp_min_t=float(df["Time_s"].min()),
        orig_exp_max_t=float(df["Time_s"].max()),
        master_min_t=float(shifted_df["Reduced_Time_s"].min()),
        master_max_t=float(shifted_df["Reduced_Time_s"].max()),
    )


# ---------------------------------------------------------------------------
# Fit Arrhenius and WLF models to optimized log10(a_T)
# ---------------------------------------------------------------------------

@dataclass
class ShiftModelFitResult:
    arrhenius_ea_kj_mol: float
    arrhenius_r2: float
    arrhenius_rmse: float
    wlf_c1: float
    wlf_c2: float
    wlf_r2: float
    wlf_rmse: float
    wlf_success: bool


def _r2_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
    return r2, rmse


def fit_shift_factor_models(
    temps_c: np.ndarray, log_aT: np.ndarray, t_ref_c: float
) -> ShiftModelFitResult:
    """Fit both Arrhenius and WLF equations to empirical/optimized log10(a_T) values."""
    t_arr = np.asarray(temps_c, dtype=float)
    y_arr = np.asarray(log_aT, dtype=float)

    # 1. Arrhenius linear closed-form fit: y = (Ea / (ln10 * R)) * (1/T - 1/T_ref)
    x_arrh = (1.0 / (t_arr + 273.15) - 1.0 / (t_ref_c + 273.15)) / (LN10 * R_GAS)
    denom = float(np.dot(x_arrh, x_arrh))
    if denom > 1e-18:
        ea_j = float(np.dot(x_arrh, y_arr) / denom)
        ea_kj = max(ea_j / 1000.0, 1.0)
    else:
        ea_kj = 100.0
    y_arrh = arrhenius_log10_aT(t_arr, t_ref_c, ea_kj)
    arrh_r2, arrh_rmse = _r2_rmse(y_arr, y_arrh)

    # 2. WLF nonlinear least squares fit
    dt = t_arr - t_ref_c
    min_dt = float(np.min(dt))
    # Keep C2 strictly greater than -min_dt + 5 K to avoid pole inside data range
    c2_lower = max(5.0, -min_dt + 5.0)
    c2_init = max(51.6, c2_lower + 20.0)

    wlf_success = False
    c1_fit, c2_fit = 17.44, c2_init
    try:
        def residuals(params: np.ndarray) -> np.ndarray:
            c1, c2 = params
            pred = (-c1 * dt) / (c2 + dt)
            return pred - y_arr

        lsq = least_squares(
            residuals,
            x0=np.array([17.44, c2_init]),
            bounds=([0.5, c2_lower], [200.0, 2000.0]),
            max_nfev=2000,
        )
        c1_fit, c2_fit = float(lsq.x[0]), float(lsq.x[1])
        wlf_success = bool(lsq.success)
    except Exception:
        wlf_success = False

    y_wlf, _ = wlf_log10_aT(t_arr, t_ref_c, c1_fit, c2_fit)
    y_wlf = np.nan_to_num(y_wlf, nan=0.0)
    wlf_r2, wlf_rmse = _r2_rmse(y_arr, y_wlf)

    return ShiftModelFitResult(
        arrhenius_ea_kj_mol=ea_kj,
        arrhenius_r2=arrh_r2,
        arrhenius_rmse=arrh_rmse,
        wlf_c1=c1_fit,
        wlf_c2=c2_fit,
        wlf_r2=wlf_r2,
        wlf_rmse=wlf_rmse,
        wlf_success=wlf_success,
    )


# ---------------------------------------------------------------------------
# Long-term performance prediction
# ---------------------------------------------------------------------------

SERVICE_HORIZONS: List[Tuple[str, float]] = [
    ("1 day", 86400.0),
    ("1 month (30 d)", 30.0 * 86400.0),
    ("1 year", 365.25 * 86400.0),
    ("5 years", 5.0 * 365.25 * 86400.0),
    ("10 years", 10.0 * 365.25 * 86400.0),
    ("20 years", 20.0 * 365.25 * 86400.0),
    ("50 years", 50.0 * 365.25 * 86400.0),
]


def format_duration_human(seconds: float) -> str:
    """Format a duration in seconds into readable engineering units."""
    if seconds < 60.0:
        return f"{seconds:.1f} seconds"
    if seconds < 3600.0:
        return f"{seconds / 60.0:.2f} minutes"
    if seconds < 86400.0:
        return f"{seconds / 3600.0:.2f} hours"
    if seconds < 30.0 * 86400.0:
        return f"{seconds / 86400.0:.2f} days"
    if seconds < 365.25 * 86400.0:
        return f"{seconds / (30.0 * 86400.0):.2f} months"
    years = seconds / (365.25 * 86400.0)
    if years < 1000.0:
        return f"{years:.2f} years"
    return f"{years:.2e} years"


def predict_long_term_performance(
    mc: MasterCurveResult, min_acceptable_modulus_mpa: float
) -> Tuple[pd.DataFrame, Optional[float], str]:
    """
    Evaluate fitted master curve at standard long-term horizons and find the
    estimated time to reach `min_acceptable_modulus_mpa`.

    Returns:
        (horizon_df, time_to_threshold_s or None, status_message)
    """
    e0_est = float(mc.prony_e_inf + np.sum(mc.prony_e_i))
    rows = []
    for label, sec in SERVICE_HORIZONS:
        mod = float(prony_modulus(np.array([sec]), mc.prony_e_inf, mc.prony_e_i, mc.prony_tau_i)[0])
        if sec <= mc.orig_exp_max_t:
            regime = "Original experimental window"
        elif sec <= mc.master_max_t:
            regime = "TTS-shifted master curve range"
        else:
            regime = "Extrapolated beyond shifted data"
        rows.append(
            {
                "Horizon": label,
                "Time_s": sec,
                "Log10_Time_s": float(np.log10(sec)),
                "Predicted_Modulus_MPa": mod,
                "Retention_pct": (mod / e0_est * 100.0) if e0_est > 0 else np.nan,
                "Data_Regime": regime,
            }
        )
    horizon_df = pd.DataFrame(rows)

    target = float(min_acceptable_modulus_mpa)
    if target >= e0_est:
        return (
            horizon_df,
            0.0,
            f"Threshold ({target:.1f} MPa) is at or above the instantaneous master-curve modulus ({e0_est:.1f} MPa).",
        )

    if target <= mc.prony_e_inf:
        return (
            horizon_df,
            None,
            (
                f"Threshold ({target:.1f} MPa) is never reached within this Prony model "
                f"because the asymptotic equilibrium modulus E_inf is {mc.prony_e_inf:.1f} MPa."
            ),
        )

    # Search over a wide log-time range [1e-6 s, 1e15 s] (~31 million years)
    log_lo, log_hi = -6.0, 15.0
    f_lo = float(prony_modulus(np.array([10.0 ** log_lo]), mc.prony_e_inf, mc.prony_e_i, mc.prony_tau_i)[0]) - target
    f_hi = float(prony_modulus(np.array([10.0 ** log_hi]), mc.prony_e_inf, mc.prony_e_i, mc.prony_tau_i)[0]) - target

    if f_lo <= 0.0:
        return (
            horizon_df,
            10.0 ** log_lo,
            f"Threshold ({target:.1f} MPa) is already reached before 1e-6 s.",
        )
    if f_hi > 0.0:
        return (
            horizon_df,
            None,
            (
                f"Threshold ({target:.1f} MPa) is not reached even after 10^15 s "
                f"(> 3 × 10^7 years) under the fitted master curve."
            ),
        )

    log_root = brentq(
        lambda lx: float(prony_modulus(np.array([10.0 ** lx]), mc.prony_e_inf, mc.prony_e_i, mc.prony_tau_i)[0]) - target,
        log_lo,
        log_hi,
    )
    t_root = 10.0 ** float(log_root)
    regime_note = (
        "within the TTS-shifted data range"
        if t_root <= mc.master_max_t
        else "in the extrapolated region beyond shifted experimental data"
    )
    msg = (
        f"Estimated time to reach {target:.1f} MPa at T_ref = {mc.anchor_temp_c:g}°C: "
        f"{format_duration_human(t_root)} ({t_root:.2e} s), located {regime_note}."
    )
    return horizon_df, t_root, msg


# ---------------------------------------------------------------------------
# Physical Aging Module (Struik Effective-Time Model for T < Tg)
# ---------------------------------------------------------------------------

def struik_effective_time(t: np.ndarray, t_e: float, mu: float) -> np.ndarray:
    """
    Compute Struik's effective time lambda(t) for a polymer aged for time t_e
    prior to loading, with aging shift rate mu in (0, 1].
    """
    t_arr = np.asarray(t, dtype=float)
    te = max(float(t_e), 1.0)
    m = float(np.clip(mu, 0.0, 1.0))
    if abs(m) < 1e-9:
        return t_arr
    if abs(m - 1.0) < 1e-6:
        return te * np.log1p(t_arr / te)
    return (te / (1.0 - m)) * (np.power(1.0 + t_arr / te, 1.0 - m) - 1.0)


def simulate_physical_aging(
    config: SimulationConfig,
    aging_temp_c: float,
    fresh_age_s: float,
    aged_age_s: float,
    mu: float,
    use_effective_time: bool = True,
    max_time_s: float = 1e7,
) -> pd.DataFrame:
    """
    Compare freshly manufactured vs physically aged polymer below Tg.
    Demonstrates slower molecular relaxation (higher E(t)) and reduced
    quasi-elastic creep compliance (D(t) ~ 1/E(t)) with increasing material age.
    """
    e_inf, e_i, tau_i_ref = get_prony_parameters(config)
    log_at_arr, _ = compute_theoretical_log10_aT(
        np.array([aging_temp_c]),
        config.t_ref_c,
        config.shift_model,
        config.ea_kj_mol,
        config.wlf_c1,
        config.wlf_c2,
    )
    log_at = 0.0 if np.isnan(log_at_arr[0]) else float(log_at_arr[0])
    tau_temp = tau_i_ref * (10.0 ** log_at)

    t_grid = np.geomspace(1.0, max(float(max_time_s), 100.0), 120)

    # Reference age is fresh_age_s -> a_te(fresh) = 1.0, a_te(aged) = (aged / fresh)^mu
    a_te_aged = (max(aged_age_s, 1.0) / max(fresh_age_s, 1.0)) ** float(np.clip(mu, 0.0, 1.0))

    if use_effective_time:
        # Momentary + ongoing aging during test (Struik effective time)
        t_eff_fresh = struik_effective_time(t_grid, fresh_age_s, mu)
        t_eff_aged = struik_effective_time(t_grid, aged_age_s, mu) / a_te_aged
        e_fresh = prony_modulus(t_eff_fresh, e_inf, e_i, tau_temp)
        e_aged = prony_modulus(t_eff_aged, e_inf, e_i, tau_temp)
    else:
        # Momentary approximation (t << t_e): tau_aged = tau_fresh * a_te_aged
        e_fresh = prony_modulus(t_grid, e_inf, e_i, tau_temp)
        e_aged = prony_modulus(t_grid, e_inf, e_i, tau_temp * a_te_aged)

    # Unaged conventional TTS baseline (no aging slowdown during test)
    e_tts_unaged = prony_modulus(t_grid, e_inf, e_i, tau_temp)

    # Quasi-elastic creep compliance approximation D(t) ~ 1 / E(t) (in 1/GPa = 1000/MPa)
    d_fresh_gpa = 1000.0 / e_fresh
    d_aged_gpa = 1000.0 / e_aged
    d_unaged_gpa = 1000.0 / e_tts_unaged

    return pd.DataFrame(
        {
            "Time_s": t_grid,
            "E_Fresh_MPa": e_fresh,
            "E_Aged_MPa": e_aged,
            "E_ConvTTS_Unaged_MPa": e_tts_unaged,
            "D_Fresh_1_per_GPa": d_fresh_gpa,
            "D_Aged_1_per_GPa": d_aged_gpa,
            "D_ConvTTS_1_per_GPa": d_unaged_gpa,
            "Aging_Shift_Factor_a_te": a_te_aged,
        }
    )


def generate_sample_csv(path: str) -> pd.DataFrame:
    """Generate an illustrative rigid uPVC experimental CSV file with slight realistic noise."""
    cfg = SimulationConfig(
        material="Rigid PVC (uPVC)",
        tg_c=80.0,
        t_ref_c=40.0,
        test_temps_c=[25.0, 40.0, 50.0, 60.0, 70.0],
        applied_strain_pct=0.1,
        e0_mpa=3000.0,
        e_inf_fraction=0.22,
        duration_s=3600.0,
        n_points=45,
        shift_model="Arrhenius",
        ea_kj_mol=180.0,
        noise_level_pct=0.4,
    )
    df, _, _ = simulate_relaxation_dataset(cfg, seed=2026)
    export_df = df[["Temperature_C", "Time_s", "Stress_MPa", "Strain"]].copy()
    export_df["Time_s"] = export_df["Time_s"].round(3)
    export_df["Stress_MPa"] = export_df["Stress_MPa"].round(5)
    export_df["Strain"] = export_df["Strain"].round(6)
    export_df.to_csv(path, index=False)
    return export_df
