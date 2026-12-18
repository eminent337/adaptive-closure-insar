# Autocorrelation Corrected and Spatially Adaptive Closure Phase Bias Theory for Sentinel-1 SBAS InSAR

## 1. Research Background and Problem Statement

Small Baseline Subset Interferometric Synthetic Aperture Radar (SBAS InSAR) is a powerful technique for measuring millimeter scale ground displacements of volcanic edifices, coastal deltas, and urban aquifers. However, recent operational Sentinel-1 studies (Ansari et al., 2021; Zheng et al., 2022) show that short temporal baseline interferograms suffer from a systematic deviation of the closure phase from zero, known as the fading signal. This accumulating bias (five to fifteen mm/yr) of the short baseline network is due to transient soil moisture dynamics, vegetation dielectric variation, and spatial multilooking and therefore may generate spurious line of sight subsidence or uplift rates (Zheng et al., 2022).

In response, Zheng et al. (2022) developed a sequential closure phase bias detection and mitigation framework inside the open source package MintPy (`src/mintpy/closure_phase_bias.py`). A direct examination of the MintPy implementation reveals three explicit methodological simplifications, which reduce its reliability on heterogeneous landscapes:

1. **Independence Assumption Across Overlapping Closure Loops:** MintPy first computes its significance threshold under the assumption that the sequential closure phases behave as independent uniformly distributed noise ($\sigma = \pi / \sqrt{3K}$). In fact, consecutive sequential closure loops at connection level $n_l$ share up to $n_l - 1$ overlapping short baseline interferograms, and ignoring this positive serial correlation underestimates the true variance of the mean closure phase.
2. **Uniform Noise Blindness to Coherent Moderate Bias:** The empirical pixel variance in MintPy is replaced by the worst case uniform noise floor ($\pi / \sqrt{3}$), which may lead to undetected coherent surfaces with moderate but persistent systematic bias ($0.3$ to $0.7$ radians per loop, corresponding to roughly $8$ to $18$ mm/yr of false deformation) being classified as clean pixels.
3. **Silent Unmasking of Decorrelated Pixels and Global Connection Level:** MintPy explicitly sets its binary clean mask to true whenever the complex closure amplitude falls below a correlation threshold ($|\bar{z}| < 0.3$), silently classifying severely decorrelated vegetated or wet soil pixels as bias free. In addition, MintPy applies a global bias free connection level $n_l$ for the entire scene in spite of the strong spatial variation of temporal decorrelation rates.

## 2. Proposed Mathematical Extension

To circumvent these three limitations while maintaining full compatibility with standard MintPy interferogram stacks (`ifgramStack.h5`), we formulate **Adaptive Closure InSAR** around three coupled components:

### 2.1 Overlap Autocorrelated Variance Inflation (Bartlett / Newey West HAC Estimator)
Given a stack of $K$ wrapped sequential closure phases $\Phi_k^{(n_l)}(x, y)$ for connection level $n_l \ge 2$, we compute the complex circular mean $\bar{z} = \frac{1}{K}\sum_{k=1}^{K} e^{j\Phi_k}$, its resultant amplitude $R = |\bar{z}|$, and its circular mean phase $\bar{\Phi} = \arg(\bar{z})$. We compute a pixel wise Variance Inflation Factor from centered wrapped phase residuals $\delta_k = \text{wrap}(\Phi_k - \bar{\Phi})$ up to the structural overlap horizon $L = \min(n_l, K - 1)$ using Bartlett triangular weights $w_\ell = 1 - \ell/(L+1)$:

$$\text{VIF}(x, y) = \max\!\left(1,\; 1 + 2\sum_{\ell=1}^{L}\left(1 - \frac{\ell}{L+1}\right)\frac{\hat{\gamma}_\ell(x,y)}{\hat{\gamma}_0(x,y) + \epsilon}\right)$$

This yields an overlap corrected effective sample size $K_{\text{eff}}(x,y) = K / \text{VIF}(x,y)$, a heteroskedasticity and autocorrelation consistent standard error $\sigma_{\text{HAC}}(x,y) = \sqrt{\hat{\gamma}_0 \cdot \text{VIF} / K}$, and the test statistic $Z_{\text{HAC}} = |\bar{\Phi}| / \sigma_{\text{HAC}}$.

### 2.2 Three Class Epistemic Risk Classification
We do not collapse uncertain pixels into a binary clean mask, but partition each valid land pixel into three explicit epistemic states:
- **Class 0 (Clean / Certified Bias Free):** $R \ge R_{\min}$ and $Z_{\text{HAC}} \le z_{\alpha}$.
- **Class 1 (Systematic Bias Detected):** $R \ge R_{\min}$ and $Z_{\text{HAC}} > z_{\alpha}$.
- **Class 2 (Uncertain / Decorrelated):** $R < R_{\min}$, flagging pixels where low closure amplitude prevents reliable certification rather than silently approving them.

### 2.3 Spatially Adaptive Connection Level Selection
Rather than imposing one global connection level across bare rock, urban infrastructure, and vegetated slopes, we evaluate candidate connection levels and assign to each pixel the highest level of connectivity $n_l^*(x,y)$ that maintains both mean long edge coherence $\bar{\gamma}_{n_l}(x,y) \ge \gamma_{\min}$ and closure amplitude stability $R_{n_l}(x,y) \ge R_{\min}$. This maximizes fading signal suppression where coherence permits while preserving phase stability in rapidly decorrelating zones.

## 3. Experimental Validation and Empirical Findings

We benchmarked the exact MintPy baseline against Adaptive Closure InSAR on MintPy's official Sentinel-1 A/B ISCE2 interferogram stack over Fernandina Volcano in the Galápagos Islands (`FernandinaSenDT128`, Zenodo DOI `10.5281/zenodo.3952953`, comprising 98 acquisitions and 288 interferograms at native 450 by 600 resolution). All empirical outputs are stored reproducibly in `output/benchmark_summary.json`.

Three concrete empirical results validate the proposed theory:

1. **Significant Overlap Autocorrelation Across Real Interferograms:** While MintPy assumes unit variance inflation ($\text{VIF} = 1.00$), real Sentinel-1 sequential closure loops exhibit a mean Bartlett VIF of `1.224` at $n_l = 2$ (95th percentile `1.627`, reducing $K_{\text{eff}}$ from `96` to `80.64`) and `1.551` at $n_l = 3$ (95th percentile `2.280`, reducing $K_{\text{eff}}$ from `95` to `66.44`). Ignoring shared interferogram edges therefore overstates effective degrees of freedom by roughly 30 percent at $n_l = 3$.
2. **Elimination of Silent Low Amplitude Certification:** At $n_l = 3$, MintPy labels `99.90%` of all pixels as clean, even though `31.87%` of the scene consists of decorrelated ocean, coastal margins, and steep caldera walls with closure amplitude below `0.30`. The three class epistemic framework cleanly separates those `31.87%` into the Uncertain class instead of silently approving them.
3. **Detection of Coherent Flank Closure Bias:** Because MintPy tests against a worst case uniform noise floor (`0.5583 rad` at $n_l = 3$), it flags only `0.10%` of pixels as biased. By replacing that uniform floor with empirical HAC variance, Adaptive Closure InSAR detects `2.85%` of coherent pixels carrying statistically significant persistent closure bias, concentrated directly along the southeast volcanic flanks and caldera lava flows where estimated line of sight bias reaches five to ten millimeters per year. Meanwhile, the spatially adaptive selector assigns `68.0%` of the domain to $n_l^* = 3$ and `32.0%` to $n_l^* = 2$.
