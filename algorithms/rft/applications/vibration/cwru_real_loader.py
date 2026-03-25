# SPDX-License-Identifier: LicenseRef-QuantoniumOS-Claims-NC
"""
cwru_real_loader.py
====================
Real CWRU bearing dataset loader for .mat files.

Dataset: Case Western Reserve University Bearing Data Center
URL:     https://engineering.case.edu/bearingdatacenter/download-data-file
Bearing: SKF6205, Drive End (DE) channel, 12 kHz sample rate

File naming convention (CWRU standard):
  Normal:          normal_<rpm>.mat
  Outer Race:      <diam>_OR_<loc>_<rpm>.mat  e.g. 0.007_OR_6205_1797.mat
  Inner Race:      <diam>_IR_<rpm>.mat         e.g. 0.007_IR_1797.mat
  Ball:            <diam>_B_<rpm>.mat          e.g. 0.007_B_1797.mat

Drive End column keys tried (CWRU uses inconsistent naming):
  DE_time, X097_DE_time, X105_DE_time, X118_DE_time, X130_DE_time,
  X169_DE_time, X185_DE_time, X197_DE_time, X209_DE_time, X222_DE_time

Author: Luis M. Minier
Patent: USPTO 19/169,399
Date:   March 2026
"""

from pathlib import Path
import numpy as np

FS_CWRU = 12000.0  # Drive End 12 kHz sample rate

# All known Drive End column names used across CWRU .mat files
_DE_KEYS = [
    "DE_time",
    "X097_DE_time", "X105_DE_time", "X118_DE_time", "X130_DE_time",
    "X169_DE_time", "X185_DE_time", "X197_DE_time", "X209_DE_time",
    "X222_DE_time", "X048_DE_time", "X049_DE_time",
]


def _load_mat(path: Path) -> np.ndarray:
    """
    Load Drive End channel from a CWRU .mat file.
    Tries scipy.io.loadmat first, then h5py for v7.3 files.
    Returns 1-D float64 array.
    """
    try:
        from scipy.io import loadmat
        mat = loadmat(str(path))
        for key in _DE_KEYS:
            if key in mat:
                return mat[key].squeeze().astype(np.float64)
        # Fallback: pick first numeric 1-D array
        for key, val in mat.items():
            if not key.startswith('_') and hasattr(val, 'squeeze'):
                arr = val.squeeze()
                if arr.ndim == 1 and len(arr) > 1000:
                    return arr.astype(np.float64)
        raise KeyError(f"No DE_time key found in {path.name}. "
                       f"Keys: {[k for k in mat if not k.startswith('_')]}")
    except NotImplementedError:
        # v7.3 HDF5 .mat file
        try:
            import h5py
        except ImportError:
            raise ImportError(
                "h5py required for CWRU v7.3 .mat files. "
                "Install with: pip install h5py"
            )
        with h5py.File(str(path), 'r') as f:
            for key in _DE_KEYS:
                if key in f:
                    return np.array(f[key]).squeeze().astype(np.float64)
            for key in f.keys():
                arr = np.array(f[key]).squeeze()
                if arr.ndim == 1 and len(arr) > 1000:
                    return arr.astype(np.float64)
        raise KeyError(f"No DE channel found in HDF5 file {path.name}")


def load_cwru_file(mat_path: str, duration_s: float = 2.0,
                  offset_s: float = 0.5) -> np.ndarray:
    """
    Load a single CWRU .mat file and return a clean signal segment.

    Parameters
    ----------
    mat_path   : str   Path to the .mat file
    duration_s : float Segment length in seconds (default 2.0 = 24000 samples)
    offset_s   : float Skip first N seconds to avoid transient (default 0.5)

    Returns
    -------
    signal : ndarray  Mean-removed, normalised vibration signal (float64)
    """
    path = Path(mat_path)
    if not path.exists():
        raise FileNotFoundError(
            f"CWRU .mat file not found: {path}\n"
            f"Download from: https://engineering.case.edu/bearingdatacenter/download-data-file"
        )
    raw = _load_mat(path)
    start = int(offset_s * FS_CWRU)
    end   = start + int(duration_s * FS_CWRU)
    if end > len(raw):
        end = len(raw)
        start = max(0, end - int(duration_s * FS_CWRU))
    seg = raw[start:end]
    seg = seg - seg.mean()          # remove DC
    peak = np.abs(seg).max()
    if peak > 1e-10:
        seg = seg / peak            # normalise to [-1, 1]
    return seg


# ---------------------------------------------------------------------------
# Convenience: auto-discover files in a folder
# ---------------------------------------------------------------------------

_FAULT_PATTERNS = {
    'OR_0007': ['0.007_OR', '007_OR', '7_OR'],
    'OR_0014': ['0.014_OR', '014_OR', '14_OR'],
    'OR_0021': ['0.021_OR', '021_OR', '21_OR'],
    'IR_0007': ['0.007_IR', '007_IR', '7_IR'],
    'IR_0014': ['0.014_IR', '014_IR', '14_IR'],
    'IR_0021': ['0.021_IR', '021_IR', '21_IR'],
    'B_0007':  ['0.007_B',  '007_B',  '7_B'],
    'B_0014':  ['0.014_B',  '014_B',  '14_B'],
    'B_0021':  ['0.021_B',  '021_B',  '21_B'],
    'normal':  ['normal', 'Normal'],
}


def discover_cwru_files(data_dir: str) -> dict:
    """
    Scan a directory for CWRU .mat files and return a dict mapping
    fault label -> list of matching file paths.

    Parameters
    ----------
    data_dir : str  Path to folder containing CWRU .mat files

    Returns
    -------
    found : dict  {label: [Path, ...], ...}  (only populated labels)
    """
    folder = Path(data_dir)
    mat_files = list(folder.glob('*.mat'))
    found = {}
    for label, patterns in _FAULT_PATTERNS.items():
        matches = []
        for f in mat_files:
            for pat in patterns:
                if pat.lower() in f.stem.lower():
                    matches.append(f)
                    break
        if matches:
            found[label] = sorted(matches)
    return found


def load_cwru_dataset(data_dir: str, duration_s: float = 2.0,
                      verbose: bool = True) -> dict:
    """
    Load all discovered CWRU .mat files in a directory.

    Parameters
    ----------
    data_dir   : str   Folder containing CWRU .mat files
    duration_s : float Segment duration per file
    verbose    : bool  Print discovery summary

    Returns
    -------
    dataset : dict  {label: [signal_array, ...], ...}

    Example
    -------
    >>> dataset = load_cwru_dataset('data/cwru/')
    >>> sig = dataset['OR_0007'][0]   # first OR 0.007" signal
    """
    found = discover_cwru_files(data_dir)
    if not found:
        raise FileNotFoundError(
            f"No CWRU .mat files found in '{data_dir}'.\n"
            f"Download from: https://engineering.case.edu/bearingdatacenter/download-data-file\n"
            f"Expected filenames like: 0.007_OR_6205_1797.mat, normal_1797.mat"
        )
    dataset = {}
    for label, paths in found.items():
        signals = []
        for p in paths:
            try:
                sig = load_cwru_file(str(p), duration_s=duration_s)
                signals.append(sig)
                if verbose:
                    print(f"  [OK] {label:12} <- {p.name}  ({len(sig)} samples)")
            except Exception as e:
                if verbose:
                    print(f"  [!!] {label:12} <- {p.name}  ERROR: {e}")
        if signals:
            dataset[label] = signals
    if verbose:
        print(f"\nLoaded {sum(len(v) for v in dataset.values())} signal(s) "
              f"across {len(dataset)} fault classes.")
    return dataset


# ---------------------------------------------------------------------------
# Quick self-test  (python cwru_real_loader.py  data_dir/)
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python cwru_real_loader.py <path_to_cwru_mat_folder>")
        print("\nDownload CWRU .mat files from:")
        print("  https://engineering.case.edu/bearingdatacenter/download-data-file")
        sys.exit(0)

    data_dir = sys.argv[1]
    print(f"Scanning '{data_dir}' for CWRU .mat files...\n")
    dataset = load_cwru_dataset(data_dir, verbose=True)
    print("\nDataset summary:")
    for label, sigs in dataset.items():
        print(f"  {label:12}: {len(sigs)} file(s), "
              f"each {len(sigs[0])/FS_CWRU:.1f}s @ {FS_CWRU:.0f} Hz")
