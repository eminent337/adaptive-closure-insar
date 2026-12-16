"""
Stream and load official MintPy real Sentinel-1 interferogram stacks from Zenodo.

Default dataset:
  FernandinaSenDT128 (Zenodo 3952953) — 98 Sentinel-1 A/B acquisitions (Dec 2014 - Jun 2018),
  official MintPy ISCE2/topsStack benchmark (Yunjun et al., 2019, Computers & Geosciences).
"""

from __future__ import annotations

import tarfile
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np

FERNANDINA_ZENODO_URL = "https://zenodo.org/api/records/3952953/files/FernandinaSenDT128.tar.xz/content"
FERNANDINA_ZENODO_FALLBACK = "https://zenodo.org/records/3952953/files/FernandinaSenDT128.tar.xz?download=1"


def download_fernandina_stack(data_dir: Path) -> Path:
    """Download and extract MintPy's official FernandinaSenDT128 real Sentinel-1 stack."""
    data_dir.mkdir(parents=True, exist_ok=True)
    # Check if already extracted
    existing = list(data_dir.rglob("ifgramStack.h5"))
    if existing:
        return existing[0]

    archive_path = data_dir / "FernandinaSenDT128.tar.xz"
    if not archive_path.exists() or archive_path.stat().st_size < 10_000_000:
        for url in (FERNANDINA_ZENODO_URL, FERNANDINA_ZENODO_FALLBACK):
            try:
                print(f"Downloading FernandinaSenDT128.tar.xz from {url} ...")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=300) as resp, open(archive_path, "wb") as f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                if archive_path.stat().st_size > 10_000_000:
                    break
            except Exception as exc:
                print(f"Download attempt failed ({url}): {exc}")

    print("Extracting ifgramStack.h5 from FernandinaSenDT128.tar.xz ...")
    with tarfile.open(archive_path, "r:xz") as tf:
        for member in tf.getmembers():
            if member.name.endswith("ifgramStack.h5") or member.name.endswith("geometryRadar.h5"):
                tf.extract(member, path=data_dir)

    found = list(data_dir.rglob("ifgramStack.h5"))
    if not found:
        raise FileNotFoundError("ifgramStack.h5 not found after extracting FernandinaSenDT128.tar.xz")
    return found[0]


def load_ifgram_stack(stack_path: Path, stride: int = 2) -> Dict[str, object]:
    """Load unwrapped phase, coherence, date pairs, and valid mask from MintPy ifgramStack.h5."""
    with h5py.File(stack_path, "r") as hf:
        raw_dates = hf["date"][:]
        date_pairs: List[Tuple[str, str]] = [
            (d[0].decode("utf-8") if isinstance(d[0], bytes) else str(d[0]),
             d[1].decode("utf-8") if isinstance(d[1], bytes) else str(d[1]))
            for d in raw_dates
        ]
        drop_ifgram = hf["dropIfgram"][:].astype(bool) if "dropIfgram" in hf else np.ones(len(date_pairs), dtype=bool)
        unw = hf["unwrapPhase"][:, ::stride, ::stride].astype(np.float32)
        coh = hf["coherence"][:, ::stride, ::stride].astype(np.float32)
        wavelength = float(hf.attrs.get("WAVELENGTH", 0.055465))

    # Mean temporal step between consecutive unique acquisitions
    unique_dates = sorted({d for p in date_pairs for d in p})
    dts = [
        (datetime.strptime(unique_dates[i + 1], "%Y%m%d") - datetime.strptime(unique_dates[i], "%Y%m%d")).days
        for i in range(len(unique_dates) - 1)
    ]
    mean_dt_days = float(np.mean(dts)) if dts else 12.0

    # Valid land mask: pixels with non-zero coherence across the stack
    mean_coh = np.nanmean(coh, axis=0)
    valid_mask = np.isfinite(mean_coh) & (mean_coh > 0.05)

    return {
        "date_pairs": date_pairs,
        "drop_ifgram": drop_ifgram,
        "unwrap_phase": unw,
        "coherence": coh,
        "valid_mask": valid_mask,
        "mean_dt_days": mean_dt_days,
        "wavelength_m": wavelength,
        "num_acquisitions": len(unique_dates),
        "num_ifgrams": len(date_pairs),
    }
