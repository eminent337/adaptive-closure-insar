"""Unit tests for Adaptive-Closure-InSAR mathematical theory and MintPy baseline parity."""

import numpy as np
import pytest

from adaptive_closure.theory import (
    CLASS_BIASED,
    CLASS_CLEAN,
    CLASS_UNCERTAIN,
    build_sequential_closure_indices,
    calc_autocorr_closure_metrics,
    calc_mintpy_baseline_mask,
    compute_sequential_closure_stack,
    estimate_velocity_bias_bound,
    select_adaptive_connection_level,
)


def _make_chain_pairs(n_dates: int, max_conn: int = 5):
    dates = [f"202001{i+1:02d}" for i in range(n_dates)]
    pairs = []
    for i in range(n_dates):
        for step in range(1, max_conn + 1):
            if i + step < n_dates:
                pairs.append((dates[i], dates[i + step]))
    return dates, pairs


def test_build_sequential_closure_indices_count():
    _, pairs = _make_chain_pairs(12, max_conn=5)
    loops_3 = build_sequential_closure_indices(pairs, conn=3)
    loops_5 = build_sequential_closure_indices(pairs, conn=5)
    assert len(loops_3) == 9
    assert len(loops_5) == 7
    assert all(len(s) == 3 for s, _ in loops_3)
    assert all(len(s) == 5 for s, _ in loops_5)


def test_autocorrelation_vif_inflates_for_overlapping_loops():
    """Overlapping sequential closure loops from noisy short-baseline edges must produce VIF > 1."""
    rng = np.random.default_rng(42)
    _, pairs = _make_chain_pairs(40, max_conn=5)
    loops = build_sequential_closure_indices(pairs, conn=5)
    # Generate noisy short-baseline interferograms on a 16x16 grid
    phase_stack = rng.normal(0.0, 0.25, size=(len(pairs), 16, 16)).astype(np.float32)
    cp_stack = compute_sequential_closure_stack(phase_stack, loops, device="cpu")
    res = calc_autocorr_closure_metrics(cp_stack, conn=5, device="cpu")
    # Overlapping edges induce positive serial correlation -> mean VIF strictly > 1.3
    assert float(res["vif"].mean()) > 1.3
    assert float(res["k_eff"].mean()) < len(loops)


def test_three_class_epistemic_catches_mintpy_silent_unmasking():
    """
    Demonstrate MintPy's silent low-amplitude unmasking AND uniform-noise blindness
    vs. our 3-class HAC epistemic separation:
      - Pixel (0, 0): Clean, coherent, zero bias
      - Pixel (0, 1): Strong coherent systematic bias (+0.85 rad per loop)
      - Pixel (0, 2): Completely decorrelated uniform random phase in [-pi, pi]
      - Pixel (0, 3): Moderate coherent bias (+0.50 rad, std=0.08) missed by MintPy's
                      uniform-noise threshold (0.7025 rad at K=60) but detected by HAC
    """
    rng = np.random.default_rng(7)
    k_num = 60
    cp = np.zeros((k_num, 1, 4), dtype=np.float32)
    cp[:, 0, 0] = rng.normal(0.0, 0.08, size=k_num)
    cp[:, 0, 1] = rng.normal(0.85, 0.08, size=k_num)
    cp[:, 0, 2] = rng.uniform(-np.pi, np.pi, size=k_num)
    cp[:, 0, 3] = rng.normal(0.50, 0.08, size=k_num)

    base = calc_mintpy_baseline_mask(cp, num_sigma=3.0, threshold_amp=0.30)
    adap = calc_autocorr_closure_metrics(cp, conn=5, num_sigma=3.0, threshold_amp=0.30, device="cpu")

    # MintPy falsely marks decorrelated pixel (0, 2) AND moderate coherent bias (0, 3) as clean!
    assert bool(base["mask_clean"][0, 0]) is True
    assert bool(base["mask_clean"][0, 1]) is False
    assert bool(base["mask_clean"][0, 2]) is True
    assert bool(base["mask_clean"][0, 3]) is True

    # Adaptive-Closure-InSAR cleanly separates all epistemic states and detects moderate bias
    assert int(adap["risk_class"][0, 0]) == CLASS_CLEAN
    assert int(adap["risk_class"][0, 1]) == CLASS_BIASED
    assert int(adap["risk_class"][0, 2]) == CLASS_UNCERTAIN
    assert int(adap["risk_class"][0, 3]) == CLASS_BIASED


def test_spatially_adaptive_connection_selection():
    coh_by_conn = {
        3: np.array([[0.85, 0.55, 0.25]], dtype=np.float32),
        5: np.array([[0.75, 0.28, 0.15]], dtype=np.float32),
    }
    amp_by_conn = {
        3: np.array([[0.90, 0.65, 0.20]], dtype=np.float32),
        5: np.array([[0.80, 0.25, 0.12]], dtype=np.float32),
    }
    best = select_adaptive_connection_level(coh_by_conn, amp_by_conn, min_coh=0.35, min_amp=0.30)
    # Pixel 0 stays coherent at n=5 -> 5; Pixel 1 decorrelates by n=5 -> 3; Pixel 2 falls back -> 3
    assert best.tolist() == [[5, 3, 3]]


def test_velocity_bias_bound_physical_magnitude():
    # Sentinel-1 C-band: 0.055465 m -> 4.4138 mm/rad
    # For avg_phase = 0.5 rad, conn = 5, dt = 12 days -> ~13.43 mm/yr
    vb = estimate_velocity_bias_bound(np.array([0.5], dtype=np.float32), conn=5, mean_dt_days=12.0)
    assert np.isclose(float(vb[0]), 13.43, atol=0.1)


def test_invalid_conn_raises():
    with pytest.raises(ValueError):
        build_sequential_closure_indices([("20200101", "20200113")], conn=2)
