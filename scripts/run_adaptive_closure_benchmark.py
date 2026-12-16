#!/usr/bin/env python3
"""
Head-to-head real-data benchmark comparing:
  1. MintPy Baseline (`closure_phase_bias.py`, Zheng et al., 2022, IEEE TGRS)
  2. Adaptive-Closure-InSAR (Overlap-Autocorrelated HAC Variance + 3-Class Epistemic Risk
     + Spatially Adaptive Connection Level n_l*(x, y))

Dataset: Official MintPy Sentinel-1 stack `FernandinaSenDT128` (Zenodo 3952953, 98 acquisitions).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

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
from adaptive_closure.zenodo_stack import download_fernandina_stack, load_ifgram_stack


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--conns", type=int, nargs="+", default=[3, 4, 5])
    args = parser.parse_args()

    t0 = time.time()
    stack_path = download_fernandina_stack(ROOT_DIR / "data")
    data = load_ifgram_stack(stack_path, stride=args.stride)

    valid = data["valid_mask"]
    n_valid = int(valid.sum())
    per_conn_summary = {}
    coh_by_conn = {}
    amp_by_conn = {}
    metrics_by_conn = {}
    baseline_by_conn = {}

    for conn in args.conns:
        loops = build_sequential_closure_indices(data["date_pairs"], conn=conn, drop_ifgram=data["drop_ifgram"])
        if len(loops) < 5:
            print(f"Skipping conn={conn}: only {len(loops)} sequential loops available.")
            continue

        cp_stack = compute_sequential_closure_stack(data["unwrap_phase"], loops, device=args.device)
        base = calc_mintpy_baseline_mask(cp_stack, num_sigma=3.0, threshold_amp=0.30)
        adap = calc_autocorr_closure_metrics(cp_stack, conn=conn, num_sigma=3.0, threshold_amp=0.30, device=args.device)

        # Mean coherence of the long edges in this connection level
        long_idxs = [long_idx for _, long_idx in loops]
        coh_by_conn[conn] = np.nanmean(data["coherence"][long_idxs], axis=0).astype(np.float32)
        amp_by_conn[conn] = adap["avg_amp"]
        metrics_by_conn[conn] = adap
        baseline_by_conn[conn] = base

        # Head-to-head statistics on valid land pixels
        mintpy_clean = base["mask_clean"] & valid
        mintpy_biased = (~base["mask_clean"]) & valid
        # Pixels MintPy silently marked clean despite amp < 0.30
        mintpy_silent_unmasked = valid & (base["avg_amp"] < 0.30)

        adap_clean = (adap["risk_class"] == CLASS_CLEAN) & valid
        adap_biased = (adap["risk_class"] == CLASS_BIASED) & valid
        adap_uncertain = (adap["risk_class"] == CLASS_UNCERTAIN) & valid

        vel_bias = estimate_velocity_bias_bound(
            adap["avg_phase"], conn=conn, mean_dt_days=data["mean_dt_days"], wavelength_m=data["wavelength_m"]
        )

        per_conn_summary[str(conn)] = {
            "num_loops": len(loops),
            "mintpy_threshold_rad": round(float(base["threshold_pha"]), 4),
            "mintpy_clean_pct": round(100.0 * float(mintpy_clean.sum()) / n_valid, 2),
            "mintpy_biased_pct": round(100.0 * float(mintpy_biased.sum()) / n_valid, 2),
            "mintpy_silent_low_amp_unmasked_pct": round(100.0 * float(mintpy_silent_unmasked.sum()) / n_valid, 2),
            "adaptive_clean_pct": round(100.0 * float(adap_clean.sum()) / n_valid, 2),
            "adaptive_biased_pct": round(100.0 * float(adap_biased.sum()) / n_valid, 2),
            "adaptive_uncertain_pct": round(100.0 * float(adap_uncertain.sum()) / n_valid, 2),
            "mean_vif": round(float(np.nanmean(adap["vif"][valid])), 3),
            "p95_vif": round(float(np.nanpercentile(adap["vif"][valid], 95)), 3),
            "mean_k_eff": round(float(np.nanmean(adap["k_eff"][valid])), 2),
            "p95_abs_vel_bias_mm_yr": round(float(np.nanpercentile(np.abs(vel_bias[valid]), 95)), 2),
        }

    if not coh_by_conn:
        raise RuntimeError("No valid connection levels could be evaluated on the stack.")

    # Spatially adaptive connection level n_l*(x, y)
    best_conn_map = select_adaptive_connection_level(coh_by_conn, amp_by_conn, min_coh=0.35, min_amp=0.30)
    conn_dist = {
        str(c): round(100.0 * float(((best_conn_map == c) & valid).sum()) / n_valid, 2)
        for c in sorted(coh_by_conn.keys())
    }

    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()

    # Primary comparison connection level (prefer highest available <= 5)
    primary_conn = max(coh_by_conn.keys())
    summary = {
        "dataset": "FernandinaSenDT128 (MintPy Official Sentinel-1 ISCE2 Stack)",
        "zenodo_doi": "10.5281/zenodo.3952953",
        "num_acquisitions": data["num_acquisitions"],
        "num_ifgrams": data["num_ifgrams"],
        "mean_dt_days": round(float(data["mean_dt_days"]), 2),
        "grid_shape": [int(valid.shape[0]), int(valid.shape[1])],
        "valid_pixels": n_valid,
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if (args.device == "cuda" and torch.cuda.is_available()) else "CPU",
        "elapsed_seconds": round(time.time() - t0, 2),
        "primary_conn": primary_conn,
        "per_connection_benchmark": per_conn_summary,
        "adaptive_conn_distribution_pct": conn_dist,
    }

    out_dir = ROOT_DIR / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "benchmark_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Figure 1: MintPy Binary Mask vs. Adaptive-Closure-InSAR 3-Class Epistemic Risk Map
    base_p = baseline_by_conn[primary_conn]
    adap_p = metrics_by_conn[primary_conn]
    mintpy_vis = np.where(valid, np.where(base_p["mask_clean"], 0, 1), np.nan)
    adap_vis = np.where(valid, adap_p["risk_class"].astype(float), np.nan)
    vel_bias_p = np.where(
        valid,
        estimate_velocity_bias_bound(
            adap_p["avg_phase"], conn=primary_conn, mean_dt_days=data["mean_dt_days"], wavelength_m=data["wavelength_m"]
        ),
        np.nan,
    )

    cmap_3 = ListedColormap(["#2ca02c", "#d62728", "#ffbf00"])
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), dpi=200)
    axes[0].imshow(mintpy_vis, cmap=cmap_3, vmin=0, vmax=2)
    axes[0].set_title(
        f"MintPy Baseline (Zheng et al., 2022, n={primary_conn})\n"
        f"Green=Clean, Red=Biased ({per_conn_summary[str(primary_conn)]['mintpy_silent_low_amp_unmasked_pct']}% silent low-amp)"
    )

    axes[1].imshow(adap_vis, cmap=cmap_3, vmin=0, vmax=2)
    axes[1].set_title(
        f"Adaptive-Closure-InSAR (HAC 3-Class, n={primary_conn})\n"
        f"Green=Clean, Red=Biased, Gold=Uncertain"
    )

    im2 = axes[2].imshow(vel_bias_p, cmap="RdBu_r", vmin=-10, vmax=10)
    axes[2].set_title(
        f"Estimated LOS Velocity Bias Bound (mm/yr)\n"
        f"p95 |bias| = {per_conn_summary[str(primary_conn)]['p95_abs_vel_bias_mm_yr']} mm/yr"
    )
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "mintpy_vs_adaptive_risk_map.png", dpi=200)
    plt.close(fig)

    # Figure 2: Autocorrelation Variance Inflation Factor (VIF) & Spatially Adaptive n_l*(x, y)
    fig2, axes2 = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=200)
    vif_vis = np.where(valid, adap_p["vif"], np.nan)
    im_v = axes2[0].imshow(vif_vis, cmap="inferno", vmin=1.0, vmax=max(2.5, float(np.nanpercentile(vif_vis, 98))))
    axes2[0].set_title(
        f"Bartlett/Newey-West Variance Inflation Factor (VIF)\n"
        f"Mean VIF = {per_conn_summary[str(primary_conn)]['mean_vif']}x (MintPy assumes 1.00x)"
    )
    plt.colorbar(im_v, ax=axes2[0], fraction=0.046)

    nl_vis = np.where(valid, best_conn_map.astype(float), np.nan)
    im_n = axes2[1].imshow(nl_vis, cmap="viridis", vmin=min(coh_by_conn.keys()), vmax=max(coh_by_conn.keys()))
    axes2[1].set_title("Spatially Adaptive Optimal Connection Level n_l*(x, y)")
    plt.colorbar(im_n, ax=axes2[1], fraction=0.046, ticks=sorted(coh_by_conn.keys()))

    for ax in axes2:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "autocorr_vif_and_adaptive_nl.png", dpi=200)
    plt.close(fig2)

    print("Adaptive-Closure-InSAR Benchmark Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
