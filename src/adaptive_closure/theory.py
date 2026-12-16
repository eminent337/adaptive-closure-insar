"""
Core mathematical formulations for Adaptive-Closure-InSAR.

Extends MintPy's sequential closure-phase bias framework (Zheng et al., 2022, IEEE TGRS)
by addressing three explicit limitations in `mintpy/closure_phase_bias.py`:
  1. Overlap autocorrelation across consecutive sequential closure loops (Bartlett/Newey-West VIF).
  2. Three-class epistemic separation (Clean / Systematic Bias / Uncertain-Decorrelated)
     instead of silently unmasking low-correlation pixels as bias-free.
  3. Spatially adaptive connection-level selection n_l*(x, y) driven by local coherence decay.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

CLASS_CLEAN = 0
CLASS_BIASED = 1
CLASS_UNCERTAIN = 2


def wrap_phase(phase: torch.Tensor) -> torch.Tensor:
    """Wrap phase angles into (-pi, pi]."""
    return torch.atan2(torch.sin(phase), torch.cos(phase))


def build_sequential_closure_indices(
    date_pairs: Sequence[Tuple[str, str]],
    conn: int,
    drop_ifgram: Sequence[bool] | None = None,
) -> List[Tuple[List[int], int]]:
    """
    Build sequential closure-phase loop indices for connection level `conn` (n_l >= 3).

    For acquisition sequence d_0, d_1, ..., d_{N-1}, each loop k forms:
        Phi_k^(n_l) = wrap( sum_{m=0}^{n_l-1} phi(d_{k+m}, d_{k+m+1}) - phi(d_k, d_{k+n_l}) )

    Returns list of (short_edge_indices, long_edge_index) tuples.
    """
    if conn < 2:
        raise ValueError(f"Connection level must be >= 2, got {conn}")

    pair_to_idx: Dict[Tuple[str, str], int] = {}
    dates_set = set()
    for idx, (d1, d2) in enumerate(date_pairs):
        if drop_ifgram is not None and not bool(drop_ifgram[idx]):
            continue
        pair_to_idx[(str(d1), str(d2))] = idx
        dates_set.add(str(d1))
        dates_set.add(str(d2))

    dates = sorted(dates_set)
    loops: List[Tuple[List[int], int]] = []
    for k in range(len(dates) - conn):
        long_pair = (dates[k], dates[k + conn])
        if long_pair not in pair_to_idx:
            continue
        short_idxs: List[int] = []
        valid = True
        for m in range(conn):
            p = (dates[k + m], dates[k + m + 1])
            if p not in pair_to_idx:
                valid = False
                break
            short_idxs.append(pair_to_idx[p])
        if valid:
            loops.append((short_idxs, pair_to_idx[long_pair]))
    return loops


def compute_sequential_closure_stack(
    phase_stack: np.ndarray,
    loops: Sequence[Tuple[List[int], int]],
    device: str = "cpu",
) -> np.ndarray:
    """
    Compute wrapped sequential closure-phase stack of shape (K, H, W) on GPU or CPU.
    """
    if len(loops) == 0:
        raise ValueError("No valid sequential closure loops found for the requested connection level.")

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    p_t = torch.as_tensor(phase_stack, dtype=torch.float32, device=dev)
    k_num = len(loops)
    _, h, w = p_t.shape
    out = torch.empty((k_num, h, w), dtype=torch.float32, device=dev)

    for k, (short_idxs, long_idx) in enumerate(loops):
        short_sum = p_t[short_idxs].sum(dim=0)
        out[k] = wrap_phase(short_sum - p_t[long_idx])

    return out.cpu().numpy()


def calc_mintpy_baseline_mask(
    closure_phases: np.ndarray,
    num_sigma: float = 3.0,
    threshold_amp: float = 0.3,
) -> Dict[str, np.ndarray]:
    """
    Exact re-implementation of MintPy's baseline closure-phase mask
    (`insarlab/MintPy/src/mintpy/closure_phase_bias.py`, Zheng et al., 2022).

    Note MintPy's two simplifying assumptions preserved faithfully here for benchmarking:
      1. Uniform i.i.d. noise threshold: threshold_pha = (pi / sqrt(3 * K)) * num_sigma.
      2. Low-amplitude unmasking: pixels with |avg_cp| < threshold_amp are forced to mask=1 (clean).
    """
    cp = np.asarray(closure_phases, dtype=np.float32)
    k_num = cp.shape[0]
    avg_cp = np.nanmean(np.exp(1j * cp), axis=0)
    amp = np.abs(avg_cp).astype(np.float32)
    phase = np.angle(avg_cp).astype(np.float32)

    threshold_pha = float(np.pi / np.sqrt(3.0 * k_num) * num_sigma)
    mask = np.ones(amp.shape, dtype=bool)
    mask[np.abs(phase) > threshold_pha] = False
    # MintPy lines 105-108: unmask areas with low correlation
    mask[amp < threshold_amp] = True

    return {
        "mask_clean": mask,
        "avg_amp": amp,
        "avg_phase": phase,
        "threshold_pha": np.float32(threshold_pha),
    }


def calc_autocorr_closure_metrics(
    closure_phases: np.ndarray,
    conn: int,
    num_sigma: float = 3.0,
    threshold_amp: float = 0.3,
    device: str = "cpu",
) -> Dict[str, np.ndarray]:
    """
    Autocorrelation-corrected sequential closure-phase bias detection and
    three-class epistemic risk classification (PyTorch CUDA/CPU vectorized).

    Because consecutive sequential closure loops at connection level `conn` share
    up to (conn - 1) short-baseline interferograms, the closure series is serially
    correlated up to lag L = min(conn, K - 1). We compute a pixel-wise Bartlett
    (Newey-West) variance inflation factor (VIF) on centered wrapped phase residuals
    and derive the overlap-corrected effective sample size K_eff = K / VIF.

    Risk classes:
      0 (CLASS_CLEAN):     amp >= threshold_amp and |avg_phase| <= num_sigma * sigma_hac
      1 (CLASS_BIASED):    amp >= threshold_amp and |avg_phase| >  num_sigma * sigma_hac
      2 (CLASS_UNCERTAIN): amp <  threshold_amp (decorrelated; cannot certify bias-free)
    """
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    cp = torch.as_tensor(closure_phases, dtype=torch.float32, device=dev)
    k_num = cp.shape[0]
    if k_num < 3:
        raise ValueError(f"Need at least 3 closure loops for autocorrelation estimation, got {k_num}")

    # Circular mean of complex phasors
    cos_m = torch.cos(cp).mean(dim=0)
    sin_m = torch.sin(cp).mean(dim=0)
    amp = torch.sqrt(cos_m * cos_m + sin_m * sin_m)
    avg_phase = torch.atan2(sin_m, cos_m)

    # Centered wrapped phase residuals delta_k in (-pi, pi]
    resid = wrap_phase(cp - avg_phase.unsqueeze(0))
    gamma_0 = (resid * resid).mean(dim=0)

    # Bartlett / Newey-West lag-window variance inflation factor (VIF)
    max_lag = min(int(conn), k_num - 1)
    vif = torch.ones_like(gamma_0)
    eps = 1e-8
    for lag in range(1, max_lag + 1):
        weight = 1.0 - (lag / float(max_lag + 1))
        gamma_l = (resid[:-lag] * resid[lag:]).mean(dim=0)
        vif = vif + 2.0 * weight * (gamma_l / (gamma_0 + eps))

    vif = torch.clamp(vif, min=1.0, max=float(max_lag + 1))
    k_eff = float(k_num) / vif

    # Overlap-corrected standard error of mean closure phase (bounded below by circular noise floor)
    sigma_hac = torch.sqrt(torch.clamp(gamma_0 * vif / float(k_num), min=1e-10))
    z_score = torch.abs(avg_phase) / (sigma_hac + eps)
    rayleigh_z = k_eff * (amp * amp)

    # Three-class epistemic risk classification
    risk_class = torch.full(amp.shape, CLASS_CLEAN, dtype=torch.int8, device=dev)
    biased_mask = (amp >= threshold_amp) & (z_score > num_sigma)
    uncertain_mask = amp < threshold_amp
    risk_class[biased_mask] = CLASS_BIASED
    risk_class[uncertain_mask] = CLASS_UNCERTAIN

    return {
        "risk_class": risk_class.cpu().numpy(),
        "avg_amp": amp.cpu().numpy().astype(np.float32),
        "avg_phase": avg_phase.cpu().numpy().astype(np.float32),
        "vif": vif.cpu().numpy().astype(np.float32),
        "k_eff": k_eff.cpu().numpy().astype(np.float32),
        "sigma_hac": sigma_hac.cpu().numpy().astype(np.float32),
        "z_score": z_score.cpu().numpy().astype(np.float32),
        "rayleigh_z": rayleigh_z.cpu().numpy().astype(np.float32),
    }


def select_adaptive_connection_level(
    coherence_by_conn: Dict[int, np.ndarray],
    closure_amp_by_conn: Dict[int, np.ndarray],
    min_coh: float = 0.35,
    min_amp: float = 0.30,
) -> np.ndarray:
    """
    Select spatially adaptive optimal bias-free connection level n_l*(x, y) per pixel.

    Longer connection levels suppress short-baseline fading-signal bias more effectively,
    but decorrelate faster in vegetated/wet-soil zones. For each pixel, we choose the
    highest candidate connection level n_l whose mean long-baseline coherence >= min_coh
    and closure amplitude >= min_amp, falling back to the smallest available n_l otherwise.
    """
    conns = sorted(coherence_by_conn.keys())
    if not conns:
        raise ValueError("coherence_by_conn must contain at least one connection level.")

    shape = coherence_by_conn[conns[0]].shape
    best_conn = np.full(shape, conns[0], dtype=np.int16)

    for c in conns:
        coh = np.asarray(coherence_by_conn[c], dtype=np.float32)
        amp = np.asarray(closure_amp_by_conn[c], dtype=np.float32)
        qualified = np.isfinite(coh) & np.isfinite(amp) & (coh >= min_coh) & (amp >= min_amp)
        best_conn[qualified] = int(c)

    return best_conn


def estimate_velocity_bias_bound(
    avg_closure_phase: np.ndarray,
    conn: int | np.ndarray,
    mean_dt_days: float,
    wavelength_m: float = 0.055465,
) -> np.ndarray:
    """
    Convert persistent mean sequential closure phase (rad) into equivalent
    Sentinel-1 LOS velocity bias bound (mm/yr):
        dv_bias = (lambda / (4 * pi)) * (avg_closure_phase / (conn * dt_yr)) * 1000
    """
    dt_yr = float(mean_dt_days) / 365.25
    if dt_yr <= 0:
        raise ValueError("mean_dt_days must be positive.")
    phase_to_mm = (float(wavelength_m) / (4.0 * np.pi)) * 1000.0
    return (phase_to_mm * np.asarray(avg_closure_phase, dtype=np.float32)) / (
        np.asarray(conn, dtype=np.float32) * dt_yr
    )
