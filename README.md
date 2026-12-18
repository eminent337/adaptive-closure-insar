# Adaptive-Closure-InSAR

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminent337/adaptive-closure-insar/blob/main/notebooks/01_adaptive_closure_insar_colab.ipynb)

**Author:** Peter Aryee ([paryee.geospatial@gmail.com](mailto:paryee.geospatial@gmail.com) | [LinkedIn](https://linkedin.com/in/paryee-geospatial))  
**Domain:** Sentinel-1 SBAS InSAR | Phase Closure Bias Theory | Geodetic Error Propagation

## Research Motivation

Operational Sentinel-1 Small Baseline Subset (SBAS) InSAR pipelines frequently suffer from a systematic, non zero phase closure bias known as the **fading signal** (Ansari et al., 2021; Zheng et al., 2022). Direct code inspection of MintPy's sequential closure phase module (`insarlab/MintPy/src/mintpy/closure_phase_bias.py`) reveals three concrete theoretical simplifications:

1. **Unmodeled Overlap Autocorrelation:** MintPy assumes consecutive sequential closure loops are independent and identically distributed ($\text{VIF} = 1.00\times$), even though neighboring loops at connection level $n_l$ share up to $n_l - 1$ overlapping short baseline interferograms.
2. **Uniform Noise Blindness to Coherent Bias:** MintPy compares mean closure phase against a worst case uniform noise floor ($\pi / \sqrt{3K}$), causing coherent surfaces with moderate yet persistent systematic bias to pass undetected.
3. **Silent Low Amplitude Unmasking and Global $n_l$:** MintPy explicitly sets its binary clean mask to `True` wherever complex closure amplitude falls below `0.30`, silently certifying severely decorrelated surfaces as bias free, while enforcing a single global connection level across the entire scene.

## Our Theoretical Extension

**Adaptive-Closure-InSAR** resolves all three limitations in a vectorized PyTorch implementation compatible with standard ISCE2 / MintPy stacks:

1. **Bartlett / Newey-West Variance Inflation Factor (VIF):** Computes pixel wise serial correlation across overlapping closure loops up to structural lag $L = \min(n_l, K - 1)$ to obtain an overlap corrected effective sample size $K_{\text{eff}} = K / \text{VIF}$ and heteroskedasticity and autocorrelation consistent standard error $\sigma_{\text{HAC}}$.
2. **Three Class Epistemic Risk Map:** Separates valid pixels into **Clean (`0`)**, **Systematic Bias Detected (`1`)**, and **Uncertain / Decorrelated (`2`)**, preventing silent false certification of decorrelated terrain.
3. **Spatially Adaptive Connection Level $n_l^*(x,y)$:** Selects the highest connection level per pixel that maintains both mean long edge coherence and closure amplitude stability.

## Verified Real-Data Benchmark (`FernandinaSenDT128`)

Evaluated head to head against the exact MintPy baseline on **288 real Sentinel-1 A/B ISCE2 interferograms** (`98` acquisitions, Dec 2014 to Jun 2018, native `450 x 600` grid = `270,000` pixels) from MintPy's official Zenodo archive (**DOI: `10.5281/zenodo.3952953`**):

| Connection Level | Sequential Loops ($K$) | Mean VIF (MintPy = `1.00x`) | p95 VIF | Effective $K_{\text{eff}}$ | MintPy Clean / Biased | MintPy Silent Low-Amp Unmasked | Adaptive Clean / Biased / Uncertain |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`n_l = 2`** | `96` | **`1.224x`** | `1.627x` | `80.64` | `99.66% / 0.34%` | `30.14%` | **`68.53% / 1.33% / 30.14%`** |
| **`n_l = 3`** | `95` | **`1.551x`** | **`2.280x`** | **`66.44`** | `99.90% / 0.10%` | **`31.87%`** | **`65.29% / 2.85% / 31.87%`** |

### Key Empirical Discoveries
- **30% Effective Sample Size Loss:** At $n_l = 3$, overlapping interferograms inflate phase variance by **`1.551x`** on average (`2.280x` at the 95th percentile), shrinking $K_{\text{eff}}$ from `95` down to `66.44`.
- **28.5x Greater Sensitivity to Real Coherent Bias:** On the volcanic flanks and caldera lava flows of Fernandina, Adaptive-Closure-InSAR detects **`2.85%`** of coherent pixels with statistically significant (`> 3σ_HAC`) persistent closure bias compared to only `0.10%` flagged by MintPy's uniform noise threshold.
- **Zero Silent Decorrelated Approvals:** Correctly isolates **`31.87%`** of decorrelated ocean and steep rim pixels as `Class 2 (Uncertain)` rather than marking them clean.
- **Adaptive Spatial Allocation:** Assigns **`68.0%`** of pixels to $n_l^* = 3$ and **`32.0%`** to $n_l^* = 2$.

![Adaptive-Closure-InSAR Architecture vs. MintPy Baseline](output/methodology_pipeline_diagram.png)

![Fernandina Volcano Real InSAR Stack & Closure Observables](output/fernandina_insar_stack_diagnostics.png)

![Direct Visual Verification Against Published insarlab/MintPy-tutorial Web Results](output/web_benchmark_comparison.png)

![Ground-Truth Coastline Validation Against Official MintPy waterMask.h5](output/official_mintpy_validation.png)

![MintPy Baseline vs. Adaptive-Closure-InSAR Risk Map](output/mintpy_vs_adaptive_risk_map.png)

![Bartlett/Newey-West VIF and Spatially Adaptive Connection Level](output/autocorr_vif_and_adaptive_nl.png)

## Quick Start & Verification

```bash
PYTHONPATH=src pytest -q
python3 scripts/run_adaptive_closure_benchmark.py --stride 1 --conns 2 3
```

Full publication-grade manuscript and mathematical derivation are documented in [`docs/PROJECT_THESIS.md`](docs/PROJECT_THESIS.md) (with a concise summary in [`docs/THEORY_AND_METHODOLOGY.md`](docs/THEORY_AND_METHODOLOGY.md)).
