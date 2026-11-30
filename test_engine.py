"""Automated scientific verification tests for the TTS Polymer Lifetime Prediction engine."""

import os
import numpy as np
import pandas as pd

from tts_engine import (
    SimulationConfig,
    arrhenius_log10_aT,
    fit_shift_factor_models,
    generate_sample_csv,
    optimize_master_curve,
    predict_long_term_performance,
    simulate_physical_aging,
    simulate_relaxation_dataset,
    validate_and_load_csv,
    wlf_log10_aT,
)
from plotting import (
    figure_to_png_bytes,
    plot_isothermal_relaxation,
    plot_long_term_prediction,
    plot_master_curve,
    plot_physical_aging,
    plot_shift_factors,
    plot_tts_shifting,
)


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sample_csv_path = os.path.join(base_dir, "sample_data.csv")

    # 1. Generate sample_data.csv
    sample_df = generate_sample_csv(sample_csv_path)
    assert os.path.exists(sample_csv_path), "sample_data.csv was not created"
    assert len(sample_df) > 100, "sample_data.csv has too few rows"

    # 2. Verify shift factor sign convention:
    #    T < T_ref => log10(a_T) > 0 (a_T > 1 => t/a_T shifts LEFT)
    #    T == T_ref => log10(a_T) == 0
    #    T > T_ref => log10(a_T) < 0 (a_T < 1 => t/a_T shifts RIGHT)
    arrh = arrhenius_log10_aT(np.array([25.0, 40.0, 70.0]), 40.0, 180.0)
    assert arrh[0] > 0.0 and abs(arrh[1]) < 1e-12 and arrh[2] < 0.0, f"Arrhenius sign error: {arrh}"

    wlf, sing = wlf_log10_aT(np.array([25.0, 40.0, 70.0]), 40.0, 17.44, 51.6)
    assert not sing and wlf[0] > 0.0 and abs(wlf[1]) < 1e-12 and wlf[2] < 0.0, f"WLF sign error: {wlf}"

    # 3. Verify default rigid uPVC simulation & faster relaxation at higher T
    cfg = SimulationConfig()
    df, true_log_aT, warn = simulate_relaxation_dataset(cfg)
    assert warn is None
    end_25 = df[df["Temperature_C"] == 25.0]["Modulus_MPa"].iloc[-1]
    end_70 = df[df["Temperature_C"] == 70.0]["Modulus_MPa"].iloc[-1]
    assert end_70 < end_25, "Higher temperature must relax faster!"

    # 4. Verify numerical master curve optimization recovers accurate shift factors
    mc = optimize_master_curve(df, cfg.t_ref_c)
    assert mc.superimposable, f"Default uPVC should be superimposable: {mc.warnings}"
    assert mc.r2_log_e > 0.999, f"Expected high R2 on noiseless data, got {mc.r2_log_e}"
    for temp, true_s in true_log_aT.items():
        opt_s = mc.optimized_log_aT[temp]
        assert abs(opt_s - true_s) < 0.12, f"Shift mismatch at {temp}C: opt={opt_s:.3f}, true={true_s:.3f}"

    # 5. Verify shift factor model fitting
    temps_arr = np.array(sorted(mc.optimized_log_aT.keys()))
    log_aT_arr = np.array([mc.optimized_log_aT[t] for t in temps_arr])
    sfit = fit_shift_factor_models(temps_arr, log_aT_arr, mc.anchor_temp_c)
    assert sfit.arrhenius_r2 > 0.99, f"Arrhenius fit R2 too low: {sfit.arrhenius_r2}"
    assert abs(sfit.arrhenius_ea_kj_mol - 180.0) < 10.0, f"Ea recovery off: {sfit.arrhenius_ea_kj_mol}"

    # 6. Verify long-term prediction & unreachable threshold handling
    hdf, t_thresh, msg = predict_long_term_performance(mc, 1500.0)
    assert len(hdf) == 7, "Must report all 7 service horizons"
    assert t_thresh is not None and t_thresh > 0
    _, t_never, msg_never = predict_long_term_performance(mc, 50.0)
    assert t_never is None and "never reached" in msg_never.lower(), f"Unreachable threshold msg: {msg_never}"

    # 7. Verify physical aging below Tg (aged has higher E(t) and lower D(t))
    adf = simulate_physical_aging(cfg, aging_temp_c=40.0, fresh_age_s=86400.0, aged_age_s=365.0 * 86400.0, mu=0.85)
    assert adf["E_Aged_MPa"].iloc[-1] > adf["E_Fresh_MPa"].iloc[-1], "Aged PVC must relax slower"
    assert adf["D_Aged_1_per_GPa"].iloc[-1] < adf["D_Fresh_1_per_GPa"].iloc[-1], "Aged PVC must have lower compliance"

    # 8. Verify CSV validation (valid + invalid cases)
    cleaned, errs, warns = validate_and_load_csv(pd.read_csv(sample_csv_path))
    assert cleaned is not None and len(errs) == 0
    bad_df = pd.DataFrame({"Temperature_C": [25], "Time_s": [10]})
    cleaned_bad, errs_bad, _ = validate_and_load_csv(bad_df)
    assert cleaned_bad is None and len(errs_bad) > 0

    # 9. Verify all 6 figures render and export to 300 DPI PNG cleanly
    figs = [
        plot_isothermal_relaxation(df),
        plot_tts_shifting(df, true_log_aT, 40.0, 0.5, "Arrhenius"),
        plot_master_curve(mc, min_acceptable_modulus_mpa=1500.0),
        plot_shift_factors(temps_arr, log_aT_arr, 40.0, 80.0, sfit),
        plot_long_term_prediction(mc, 1500.0, t_thresh),
        plot_physical_aging(adf, 40.0, "1 d", "365 d", 0.85),
    ]
    for i, fig in enumerate(figs, 1):
        png = figure_to_png_bytes(fig, dpi=300)
        assert len(png) > 10000 and png[:8] == b"\x89PNG\r\n\x1a\n", f"Figure {i} PNG invalid"

    print("ALL_TESTS_PASSED")
    print(f"Master curve R2 = {mc.r2_log_e:.6f}, RMSE_MPa = {mc.rmse_mpa:.3f}, E_inf = {mc.prony_e_inf:.1f} MPa")
    print(f"Recovered Ea = {sfit.arrhenius_ea_kj_mol:.2f} kJ/mol (R2 = {sfit.arrhenius_r2:.5f})")
    print(f"Threshold message: {msg}")
    print(f"Unreachable message: {msg_never}")


if __name__ == "__main__":
    main()
