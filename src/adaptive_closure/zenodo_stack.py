"""
Stream and load official MintPy real Sentinel-1 ISCE2 interferogram stacks from Zenodo.

Default dataset:
  FernandinaSenDT128 (Zenodo 3952953) — 98 Sentinel-1 A/B acquisitions (Dec 2014 - Jun 2018),
  288 ISCE2/topsStack interferograms, official MintPy benchmark (Yunjun et al., 2019).
"""

from __future__ import annotations

import re
import tarfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import requests

FERNANDINA_ZENODO_URL = "https://zenodo.org/api/records/3952953/files/FernandinaSenDT128.tar.xz/content"


def download_fernandina_stack(data_dir: Path) -> Path:
    """Download and extract MintPy's official FernandinaSenDT128 real Sentinel-1 ISCE2 stack."""
    data_dir.mkdir(parents=True, exist_ok=True)
    ifg_dir = data_dir / "FernandinaSenDT128" / "merged" / "interferograms"
    if ifg_dir.exists() and any(ifg_dir.iterdir()):
        return ifg_dir

    archive_path = data_dir / "FernandinaSenDT128.tar.xz"
    if not archive_path.exists() or archive_path.stat().st_size < 700_000_000:
        print(f"Downloading FernandinaSenDT128.tar.xz (~750 MB) from {FERNANDINA_ZENODO_URL} ...")
        with requests.get(FERNANDINA_ZENODO_URL, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            with open(archive_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)

    print("Extracting FernandinaSenDT128.tar.xz ...")
    with tarfile.open(archive_path, "r:xz") as tf:
        tf.extractall(path=data_dir)

    if not ifg_dir.exists():
        raise FileNotFoundError(f"Expected interferograms directory not found at {ifg_dir}")
    return ifg_dir


def _parse_vrt_shape(vrt_path: Path) -> Tuple[int, int]:
    text = vrt_path.read_text(encoding="utf-8")
    mx = re.search(r'rasterXSize="(\d+)"', text)
    my = re.search(r'rasterYSize="(\d+)"', text)
    if not mx or not my:
        raise ValueError(f"Could not parse raster dimensions from {vrt_path}")
    return int(my.group(1)), int(mx.group(1))


def load_ifgram_stack(ifg_dir: Path, stride: int = 1) -> Dict[str, object]:
    """Load real ISCE2 BIL unwrapped phase (`filt_fine.unw`) and coherence (`filt_fine.cor`)."""
    pair_dirs = sorted([p for p in ifg_dir.iterdir() if p.is_dir() and "_" in p.name])
    if not pair_dirs:
        raise FileNotFoundError(f"No interferogram directories found in {ifg_dir}")

    h_full, w_full = _parse_vrt_shape(pair_dirs[0] / "filt_fine.unw.vrt")
    h = len(range(0, h_full, stride))
    w = len(range(0, w_full, stride))

    date_pairs: List[Tuple[str, str]] = []
    unw_list: List[np.ndarray] = []
    coh_list: List[np.ndarray] = []

    for pdir in pair_dirs:
        unw_file = pdir / "filt_fine.unw"
        cor_file = pdir / "filt_fine.cor"
        if not unw_file.exists() or not cor_file.exists():
            continue
        d1, d2 = pdir.name.split("_")[:2]
        # ISCE2 BIL format: (H, 2, W) float32 -> band 1 (index 1) is unwrapped phase in radians
        unw_raw = np.fromfile(unw_file, dtype="<f4").reshape(h_full, 2, w_full)[:, 1, :]
        cor_raw = np.fromfile(cor_file, dtype="<f4").reshape(h_full, w_full)
        date_pairs.append((d1, d2))
        unw_list.append(unw_raw[::stride, ::stride])
        coh_list.append(cor_raw[::stride, ::stride])

    unw = np.stack(unw_list, axis=0).astype(np.float32)
    coh = np.stack(coh_list, axis=0).astype(np.float32)
    drop_ifgram = np.ones(len(date_pairs), dtype=bool)

    unique_dates = sorted({d for p in date_pairs for d in p})
    dts = [
        (datetime.strptime(unique_dates[i + 1], "%Y%m%d") - datetime.strptime(unique_dates[i], "%Y%m%d")).days
        for i in range(len(unique_dates) - 1)
    ]
    mean_dt_days = float(np.mean(dts)) if dts else 12.0

    # Valid land mask: exclude ocean/no-data pixels where phase and coherence are identically zero
    mean_coh = np.nanmean(coh, axis=0)
    nonzero_phase = np.nanmean(np.abs(unw) > 1e-6, axis=0) > 0.5
    valid_mask = np.isfinite(mean_coh) & (mean_coh > 0.05) & nonzero_phase

    return {
        "date_pairs": date_pairs,
        "drop_ifgram": drop_ifgram,
        "unwrap_phase": unw,
        "coherence": coh,
        "valid_mask": valid_mask,
        "mean_dt_days": mean_dt_days,
        "wavelength_m": 0.055465,  # Sentinel-1 C-band
        "num_acquisitions": len(unique_dates),
        "num_ifgrams": len(date_pairs),
        "native_shape": (h_full, w_full),
        "loaded_shape": (h, w),
    }
