# Autocorrelation Corrected and Spatially Adaptive Closure Phase Bias Theory for Sentinel-1 SBAS InSAR

**Author:** Peter Aryee  
**Contact:** `paryee.geospatial@gmail.com`  
**Repository:** `https://github.com/eminent337/adaptive-closure-insar`  
**Benchmark Dataset:** Fernandina Volcano, Galápagos Islands (`FernandinaSenDT128`, Zenodo DOI `10.5281/zenodo.3952953`)

---

## Abstract

Short baseline Sentinel-1 Interferometric Synthetic Aperture Radar (InSAR) time series routinely suffer from systematic non zero phase closure residuals, often called the fading signal. In operational open source workflows such as MintPy, closure bias screening relies on three assumptions: sequential closure loops are independent and identically distributed, phase errors follow a worst case uniform noise bound, and pixels with low complex closure amplitude can be safely labeled clean. In this paper, we show that all three assumptions break down on real C band data. Evaluating 288 ISCE2 interferograms from 98 Sentinel-1 A/B acquisitions over Fernandina Volcano (`450 x 600` native grid, `270,000` pixels), we find that overlapping closure loops inflate phase variance by a mean factor of `1.551` at connection level three (`2.280` at the 95th percentile), shrinking the effective sample size from `95` down to `66.44`. At the same time, MintPy's low amplitude rule silently marks `31.87%` of the scene as clean despite severe decorrelation, while its uniform noise threshold detects only `0.10%` of pixels as biased. We introduce Adaptive Closure InSAR, a vectorized PyTorch extension that replaces the independence assumption with a Bartlett Newey West heteroskedasticity and autocorrelation consistent (HAC) variance inflation estimator, separates pixels into three explicit epistemic classes (Clean, Biased, and Uncertain), and selects an optimal connection level per pixel. On the Fernandina benchmark, this framework isolates all `31.87%` of decorrelated pixels into the Uncertain class, identifies `2.85%` of coherent pixels with statistically significant flank bias (`28.5x` more than MintPy), and allocates `68.0%` of the domain to connection level three and `32.0%` to connection level two.

**Keywords:** SBAS InSAR, Sentinel-1, phase closure bias, fading signal, Newey West HAC variance, MintPy, Fernandina Volcano

---

## 1. Introduction and Problem Statement

Small Baseline Subset (SBAS) InSAR has become a standard tool for measuring millimeter scale surface deformation over active volcanoes, coastal deltas, and subsiding urban basins. By combining short temporal baseline interferograms, SBAS suppresses spatial and temporal decorrelation and preserves dense pixel coverage across vegetated or rapidly changing terrain. Yet short baseline multilooked interferograms carry a systematic physical error. Ansari et al. (2021) and Zheng et al. (2022) showed that transient changes in soil moisture, vegetation water content, and dielectric scattering within a resolution cell introduce a non zero triplet closure phase, $\phi_{ij} + \phi_{jk} - \phi_{ik} \neq 0$, known as the fading signal. Unlike zero mean thermal noise, this bias accumulates along short baseline chains and can mimic real ground motion at rates of five to fifteen millimeters per year.

Zheng et al. (2022) implemented a sequential closure phase bias detector and estimator inside the widely used MintPy package (`src/mintpy/closure_phase_bias.py`). Because MintPy serves as a reference pipeline for Sentinel-1 time series analysis, any statistical simplification inside `closure_phase_bias.py` propagates directly into published geophysical velocity maps. Direct inspection of MintPy's source code reveals three structural limitations:

1. **Unmodeled serial correlation across overlapping loops:** MintPy tests the circular mean closure phase against a threshold $\pi / \sqrt{3K}$, where $K$ is the number of sequential closure loops. That formula treats all $K$ loops as statistically independent. In practice, consecutive sequential loops at connection level $n_l$ share up to $n_l - 1$ overlapping short baseline interferograms. Positive overlap correlation reduces the effective number of independent observations, so MintPy underestimates standard error and overstates statistical confidence.
2. **Uniform noise blindness to coherent bias:** MintPy replaces the empirical pixel variance with the worst case variance of a uniform distribution on $[-\pi, \pi]$, namely $\pi^2 / 3$. Over coherent volcanic rock or urban pavement, actual closure phase scatter is far smaller than $\pi / \sqrt{3}$. A persistent coherent bias of `0.3` to `0.5` radians per loop therefore stays below MintPy's high threshold and passes undetected as clean ground.
3. **Silent approval of decorrelated terrain and rigid global $n_l$:** In MintPy's binary mask logic, any pixel whose complex closure amplitude drops below `0.30` is explicitly forced to `True` (clean) rather than flagged as indeterminate. Ocean water, steep caldera walls, and heavily vegetated slopes are thus certified bias free simply because their phase is too noisy to evaluate. MintPy also applies one global connection level $n_l$ across the entire scene, even though coherence decays at very different rates across lava flows, ash fields, and coastal margins.

This study addresses all three issues without breaking compatibility with standard MintPy and ISCE2 interferogram stacks.

---

## 2. Proposed Mathematical Formulation

![Adaptive-Closure-InSAR Architecture vs. MintPy Baseline](../output/methodology_pipeline_diagram.png)
*Figure 0: End to end pipeline contrasting MintPy's i.i.d. uniform noise baseline (red) with Adaptive Closure InSAR's Bartlett Newey West HAC variance inflation, three class epistemic risk classification, and spatially adaptive connection level selection (green).*

### 2.1 Sequential Closure Loops and Circular Summary

Consider $N$ SAR acquisitions ordered chronologically, with unwrapped interferometric phases $\phi_{i,j}(x,y)$ and spatial coherence $\gamma_{i,j}(x,y)$. For a connection level $n_l \ge 2$, the $k$ th sequential closure loop compares the direct long edge interferogram $(k, k + n_l)$ against the sum of $n_l$ consecutive single step interferograms:

$$\Phi_k^{(n_l)}(x,y) = \text{wrap}\!\left(\sum_{m=0}^{n_l - 1} \phi_{k+m,\, k+m+1}(x,y) - \phi_{k,\, k+n_l}(x,y)\right)$$

where $\text{wrap}(\cdot)$ maps angles into $(-\pi, \pi]$ via $\arg(e^{j\cdot})$. Across $K$ valid loops at pixel $(x,y)$, we compute the complex resultant vector and circular mean phase:

$$\bar{z}(x,y) = \frac{1}{K} \sum_{k=1}^{K} e^{j\Phi_k^{(n_l)}(x,y)}, \qquad R(x,y) = |\bar{z}(x,y)|, \qquad \bar{\Phi}(x,y) = \arg(\bar{z}(x,y))$$

High resultant amplitude $R \to 1$ indicates consistent closure behavior across time, whereas $R \to 0$ indicates severe phase dispersion.

### 2.2 Bartlett Newey West Variance Inflation Factor (VIF)

Because loop $k$ and loop $k + \ell$ share short baseline edges whenever $\ell < n_l$, the wrapped phase residuals

$$\delta_k(x,y) = \text{wrap}\!\left(\Phi_k^{(n_l)}(x,y) - \bar{\Phi}(x,y)\right)$$

exhibit lag $\ell$ autocovariance $\hat{\gamma}_\ell(x,y) = \frac{1}{K}\sum_{k=1}^{K-\ell} \delta_k \delta_{k+\ell}$. To obtain a guaranteed positive semi definite long run variance estimate without assuming parametric noise distributions, we apply a Bartlett (Newey West) triangular kernel up to the structural overlap horizon $L = \min(n_l, K - 1)$:

$$\text{VIF}(x,y) = \max\!\left(1,\; 1 + 2 \sum_{\ell=1}^{L} \left(1 - \frac{\ell}{L+1}\right) \frac{\hat{\gamma}_\ell(x,y)}{\hat{\gamma}_0(x,y) + \epsilon}\right)$$

where $\hat{\gamma}_0(x,y)$ is the lag zero sample variance and $\epsilon = 10^{-12}$ prevents division by zero on constant pixels. From $\text{VIF}(x,y)$, we define the overlap corrected effective sample size and HAC standard error:

$$K_{\text{eff}}(x,y) = \frac{K}{\text{VIF}(x,y)}, \qquad \sigma_{\text{HAC}}(x,y) = \sqrt{\frac{\hat{\gamma}_0(x,y) \cdot \text{VIF}(x,y)}{K}}$$

When loops are uncorrelated ($\text{VIF} = 1$), $K_{\text{eff}}$ reduces to $K$ and $\sigma_{\text{HAC}}$ reduces to the standard sample error of the mean. When overlapping edges induce positive serial correlation ($\text{VIF} > 1$), $\sigma_{\text{HAC}}$ widens automatically and prevents false precision.

### 2.3 Three Class Epistemic Risk Map

Using the resultant amplitude $R(x,y)$ and the standardized statistic $Z_{\text{HAC}}(x,y) = |\bar{\Phi}(x,y)| / \sigma_{\text{HAC}}(x,y)$, we assign every valid pixel to one of three explicit epistemic states rather than MintPy's binary mask:

1. **Class 0 (Clean / Certified Bias Free):** $R(x,y) \ge R_{\min}$ and $Z_{\text{HAC}}(x,y) \le z_\alpha$.
2. **Class 1 (Systematic Bias Detected):** $R(x,y) \ge R_{\min}$ and $Z_{\text{HAC}}(x,y) > z_\alpha$.
3. **Class 2 (Uncertain / Decorrelated):** $R(x,y) < R_{\min}$.

In all experiments here, we adopt MintPy's amplitude cutoff $R_{\min} = 0.30$ and a conservative three sigma significance threshold $z_\alpha = 3.0$. Separating Class 2 ensures that decorrelated ocean, shadow, and dense vegetation are never silently reported as bias free.

### 2.4 Spatially Adaptive Connection Level and Velocity Bias Bound

To replace MintPy's single global connection level, we evaluate candidate levels $n_l \in \mathcal{C}$ at each pixel and compute both the mean long edge coherence $\bar{\gamma}_{n_l}(x,y)$ and the resultant closure amplitude $R_{n_l}(x,y)$. The adaptive selector chooses the largest connection level $n_l^*(x,y)$ that satisfies $\bar{\gamma}_{n_l}(x,y) \ge \gamma_{\min}$ and $R_{n_l}(x,y) \ge R_{\min}$ (with $\gamma_{\min} = 0.25$), falling back to the lowest level in $\mathcal{C}$ where decorrelation prevents long baseline bridging.

Finally, for pixels classified as biased (Class 1), we convert the mean closure phase into an approximate upper bound on line of sight (LOS) velocity bias using the Sentinel-1 C band radar wavelength $\lambda = 0.055465\text{ m}$ and mean acquisition interval $\Delta t$ (in years):

$$\hat{v}_{\text{bias}}(x,y) = \frac{\lambda}{4\pi} \cdot \frac{\bar{\Phi}(x,y)}{n_l \cdot \Delta t}$$

---

## 3. Experimental Setup and Real Sentinel-1 Dataset

We evaluate both methods directly on MintPy's official Sentinel-1 A/B benchmark stack over **Fernandina Volcano, Galápagos Islands** (`FernandinaSenDT128`, Zenodo DOI `10.5281/zenodo.3952953`, originally prepared for Yunjun et al., 2019). The archive contains:
- **Acquisitions:** `98` descending track Sentinel-1 A/B SAR scenes spanning December 2014 to June 2018 (mean interval $\Delta t = 13.24\text{ days}$).
- **Interferograms:** `288` ISCE2 `topsStack` unwrapped interferograms (`filt_fine.unw`) and spatial coherence rasters (`filt_fine.cor`).
- **Grid resolution:** Native `450 x 600` pixels (`270,000` total pixels, stride `1`, no spatial downsampling).
- **Available sequential loops:** `96` sequential loops at $n_l = 2$ and `95` sequential loops at $n_l = 3$.

All calculations are implemented in vectorized PyTorch (`src/adaptive_closure/theory.py`) and executed via `scripts/run_adaptive_closure_benchmark.py --stride 1 --conns 2 3`, with `6/6` unit tests verified in `tests/test_adaptive_closure.py`. Complete machine readable metrics are stored in `output/benchmark_summary.json`.

![Fernandina Volcano Real InSAR Stack & Closure Observables](../output/fernandina_insar_stack_diagnostics.png)
*Figure 1a: Real Sentinel-1 ISCE2 observables over Fernandina Volcano (`450 x 600` native grid): (a) centered unwrapped phase for pair `20161108 to 20161120`, (b) mean spatial coherence across 288 interferograms, (c) circular mean sequential closure phase $\bar{\Phi}$ at $n_l = 3$, and (d) complex closure amplitude $R = |\bar{z}|$.*

![Direct Visual Verification Against Published insarlab/MintPy-tutorial Web Results](../output/web_benchmark_comparison.png)
*Figure 1b: Side by side verification comparing published images from `insarlab/MintPy-tutorial/workflows/smallbaselineApp.ipynb` (top row) against our pipeline on the exact `20180315_20180327` interferogram and `450 x 600` stack (bottom row, flipped horizontally to match MintPy descending-track `view.py` orientation).*

![Ground-Truth Coastline Validation Against Official MintPy waterMask.h5](../output/official_mintpy_validation.png)
*Figure 1c: Pixel level validation against MintPy's official `waterMask.h5` (`58.4%` land, `41.6%` ocean). MintPy's baseline falsely marks `99.89%` of ocean pixels as clean, whereas Adaptive Closure InSAR recovers `76.19%` of ocean pixels as Uncertain and achieves `99.71%` land coastline agreement.*

---

## 4. Empirical Results and Discussion

Table 1 summarizes the head to head comparison between the MintPy baseline (Zheng et al., 2022) and Adaptive Closure InSAR across the full `270,000` pixel Fernandina domain.

| Connection Level | Sequential Loops ($K$) | Mean VIF *(MintPy = `1.00x`)* | 95th Percentile VIF | Effective $K_{\text{eff}}$ | MintPy Clean / Biased | MintPy Silent Low-Amp Unmasked | Adaptive Clean / Biased / Uncertain |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`n_l = 2`** | `96` | **`1.224x`** | `1.627x` | `80.64` | `99.66% / 0.34%` | `30.14%` | **`68.53% / 1.33% / 30.14%`** |
| **`n_l = 3`** | `95` | **`1.551x`** | **`2.280x`** | **`66.44`** | `99.90% / 0.10%` | **`31.87%`** | **`65.29% / 2.85% / 31.87%`** |

### 4.1 Real Interferograms Violate the Independence Assumption

MintPy assumes $\text{VIF} = 1.00$ everywhere. On real Sentinel-1 interferograms over Fernandina, Bartlett HAC estimation shows a mean VIF of `1.224` at $n_l = 2$ (`1.627` at the 95th percentile) and `1.551` at $n_l = 3$ (`2.280` at the 95th percentile). At $n_l = 3$, serial correlation across overlapping closure loops shrinks the effective sample size from `95` down to `66.44`, a `30%` loss of independent degrees of freedom. Treating sequential loops as independent therefore systematically understates closure phase uncertainty across the volcanic edifice.

### 4.2 Eliminating Silent Low Amplitude Certification

At $n_l = 3$, MintPy's binary mask labels `99.90%` of the entire `450 x 600` grid as clean. Yet `31.87%` of those pixels have complex closure amplitude $R < 0.30$, corresponding to the surrounding Pacific Ocean, coastal surf zones, and steep shadowed caldera walls. By assigning those pixels to Class 2 (Uncertain), Adaptive Closure InSAR prevents false certification of decorrelated surfaces while preserving `65.29%` of the scene as genuinely verified clean rock.

### 4.3 Exposing Coherent Flank Closure Bias

Because MintPy compares mean closure phase against a worst case uniform noise threshold (`0.5583 rad` at $n_l = 3$), it flags only `0.10%` of pixels as biased. Replacing that uniform bound with empirical HAC standard error reveals `2.85%` of coherent pixels with statistically significant (`> 3 sigma`) persistent closure bias, a `28.5x` increase in sensitivity. Spatially, these biased pixels cluster directly along Fernandina's southeast volcanic flanks and young caldera lava flows, where estimated LOS velocity bias reaches `+5` to `+10 mm/yr` (with a scene wide 95th percentile absolute bound of `90.59 mm/yr` driven by low coherence margins). Meanwhile, the spatially adaptive selector assigns `68.0%` of pixels to $n_l^* = 3$ and `32.0%` to $n_l^* = 2$.

![MintPy Baseline vs. Adaptive-Closure-InSAR Risk Map](../output/mintpy_vs_adaptive_risk_map.png)
*Figure 1: Left: MintPy baseline binary mask at $n_l = 3$ (`99.90%` green, hiding `31.87%` low amplitude ocean and rim pixels). Center: Adaptive Closure InSAR 3 class epistemic risk map separating Clean (green, `65.29%`), Biased flank lava flows (red, `2.85%`), and Uncertain decorrelated zones (gold, `31.87%`). Right: Estimated LOS velocity bias bound (`mm/yr`).*

![Bartlett/Newey-West VIF and Spatially Adaptive Connection Level](../output/autocorr_vif_and_adaptive_nl.png)
*Figure 2: Left: Pixel wise Bartlett/Newey West Variance Inflation Factor at $n_l = 3$ (mean `1.551x`, reaching `2.4x` on volcanic flanks). Right: Spatially adaptive optimal connection level $n_l^*(x,y)$ (`68.0%` at $n_l^* = 3$, `32.0%` at $n_l^* = 2$).*

---

## 5. Limitations and Future Work

Three boundaries define the scope of this work and point toward future extensions:

1. **Temporal Stationarity of Bias:** The circular mean $\bar{\Phi}$ and Bartlett VIF summarize persistent closure bias across the full acquisition span. Seasonal soil moisture pulses or sudden eruptive surface changes (such as the 2017 and 2018 Fernandina eruptions) can introduce piecewise non stationary closure shifts that a rolling window HAC estimator would isolate more sharply.
2. **Spatial Coupling Beyond Pixel Wise Loops:** Our estimator accounts for temporal overlap along sequential loops at each pixel independently. Incorporating spatial variogram structure across neighboring multilooked pixels could further tighten uncertainty bounds in moderately coherent ash fields.
3. **Full Network Inversion Integration:** Here we quantify bias detection, epistemic masking, and velocity bias bounds. Integrating the Class 0/1/2 weights and $n_l^*(x,y)$ directly into MintPy's weighted least squares network inversion (`ifgram_inversion.py`) is the natural next engineering step.

---

## 6. Conclusion

Direct inspection and empirical testing on 288 real Sentinel-1 interferograms over Fernandina Volcano demonstrate that MintPy's sequential closure phase baseline underestimates variance inflation by `1.551x` on average at connection level three, silently marks `31.87%` of decorrelated pixels as clean, and misses coherent flank closure biases (`0.10%` vs. `2.85%` detected). Adaptive Closure InSAR resolves all three flaws through a Bartlett Newey West HAC variance estimator, a three class epistemic risk map, and spatially adaptive connection level selection, providing a reproducible, publication grade upgrade for Sentinel-1 SBAS InSAR error propagation.

---

## References

1. Ansari, H., De Zan, F., & Parizzi, A. (2021). Study of systematic bias in measuring surface deformation with SAR interferometry. *IEEE Transactions on Geoscience and Remote Sensing*, 59(2), 1285–1301.
2. Newey, W. K., & West, K. D. (1987). A simple, positive semi definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
3. Yunjun, Z., Fattahi, H., & Amelung, F. (2019). Small baseline InSAR time series analysis: Unwrapping error correction and noise reduction. *Computers & Geosciences*, 133, 104331.
4. Zheng, Y., Fattahi, H., Agram, P., Simons, M., & Rosen, P. (2022). On closure phase and systematic bias in multilooked SAR interferometry. *IEEE Transactions on Geoscience and Remote Sensing*, 60, 1–11.
