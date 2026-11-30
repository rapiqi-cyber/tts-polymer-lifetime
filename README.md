# Time–Temperature Superposition (TTS) and Polymer Lifetime Prediction

An interactive scientific Python and Streamlit application demonstrating how short-term isothermal stress relaxation experiments conducted across multiple temperatures can be combined into a continuous master curve to estimate long-term polymer viscoelastic behavior.

Rigid unplasticized PVC (uPVC) is provided as the default illustrative case study, alongside support for custom polymer parameters and user-uploaded experimental CSV datasets.

---

## Scientific Features

1. **Generalized Maxwell / Prony Series Stress Relaxation**
   $$E(t) = E_\infty + \sum_{i=1}^{N} E_i \exp\!\left(-\frac{t}{\tau_i}\right)$$
   Generates isothermal stress relaxation curves on log–log axes without artificially forcing terminal flow ($E_\infty \ge 0$).

2. **Interactive Time–Temperature Superposition (0%–100% Shifting Slider)**
   Uses the shift-factor convention:
   $$a_T = \frac{\tau(T)}{\tau(T_{\text{ref}})}, \qquad t_r = \frac{t}{a_T}$$
   - Cold curves ($T < T_{\text{ref}}$, $a_T > 1$) shift **left**.
   - Reference curve ($T = T_{\text{ref}}$, $a_T = 1$) remains **stationary**.
   - Hot curves ($T > T_{\text{ref}}$, $a_T < 1$) shift **right**.
   - Exact curve shapes are preserved during horizontal translation.

3. **Numerical Master Curve Construction & Superimposability Diagnostics**
   - Optimizes horizontal shift factors from overlapping isothermal curves using SciPy.
   - Fits a continuous non-negative Prony master curve and reports $R^2$ and RMSE.
   - Automatically warns when curves exhibit insufficient overlap or high superposition error.
   - Visually distinguishes the **original experimental window**, **TTS-shifted master curve range**, and **extrapolated prediction range**.

4. **Shift Factor Model Comparison (Arrhenius vs WLF)**
   - Plots $\log_{10}(a_T)$ against temperature and fits both Arrhenius ($E_a$) and Williams–Landel–Ferry ($C_1, C_2$) equations with goodness-of-fit metrics.

5. **Long-Term Performance Prediction (1 Day to 50 Years)**
   - Estimates relaxation modulus at 1 day, 1 month, 1 year, 5 years, 10 years, 20 years, and 50 years.
   - Solves for the time required to reach a user-defined minimum acceptable modulus, or clearly reports if the threshold is never reached within the model.
   - Explicitly separates stiffness/serviceability thresholds from material fracture or catastrophic failure.

6. **Physical Aging Module Below $T_g$**
   - Uses Struik's aging shift factor $a_{t_e} = (t_e / t_{e,\text{ref}})^\mu$ and effective-time theory to compare freshly manufactured vs physically aged PVC.
   - Demonstrates slower molecular relaxation and reduced quasi-elastic creep compliance due to decreasing free volume, and explains why conventional TTS breaks down during physical aging.

7. **Experimental CSV Import & Publication-Quality Exports**
   - Upload CSV files with columns `Temperature_C`, `Time_s`, `Stress_MPa`, `Strain` (computes $E(t) = \sigma(t) / \varepsilon$ with full validation).
   - Export every graph as a **300 DPI PNG** and every calculated table as **CSV**.

---

## Project Structure

```text
tts-polymer-lifetime/
├── app.py                 # Six-tab Streamlit scientific dashboard
├── tts_engine.py          # Viscoelastic models, numerical TTS optimization, physical aging
├── plotting.py            # Publication-quality Matplotlib figures & 300 DPI export
├── sample_data.csv        # Illustrative rigid uPVC stress relaxation CSV dataset
├── requirements.txt       # Python package dependencies
├── test_engine.py         # Automated scientific & plotting verification tests
├── .streamlit/config.toml # Clean white-background scientific theme
└── README.md
```

---

## Installation & Running Locally

1. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

2. Launch the interactive application:
   ```bash
   streamlit run app.py
   ```

3. Open the local URL shown in your terminal (typically `http://localhost:8501`).

---

## Scientific Disclaimers

- **Illustrative Defaults:** Built-in parameters for rigid uPVC and other polymer presets are illustrative parameters for university teaching and demonstration, not experimentally certified design allowables.
- **Limitations of Conventional TTS:** Standard TTS assumes thermorheological simplicity and linear viscoelasticity. It does not account for physical aging below $T_g$, chemical/UV/thermal degradation, environmental stress cracking, or non-linear high-strain behavior.
