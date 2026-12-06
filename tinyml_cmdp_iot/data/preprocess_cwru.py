"""
File-level CWRU Bearing Dataset Preprocessing, Dual-Rate Anti-Aliased Resampling,
TKEO Feature Extraction, and Imbalanced Industrial Lifecycle Stream Builder.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio
from scipy import signal
import yaml


def load_cmdp_config(config_path: Optional[Path] = None) -> Dict:
    if config_path is None:
        config_path = Path(__file__).resolve().parents[1] / "configs" / "cmdp_config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def synthesize_bearing_recording(
    duration_sec: float,
    fs: int = 12000,
    rpm: float = 1772.0,
    fault_type: Optional[str] = None,
    severity: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Generates a continuous 12 kHz bearing vibration recording with physical
    kinematic defect frequencies (BPFO/BPFI) and housing resonance (~3.1 kHz).
    """
    rng = np.random.RandomState(seed)
    n_samples = int(duration_sec * fs)
    t = np.arange(n_samples) / fs
    fr = rpm / 60.0

    # Shaft rotational harmonics + sensor noise
    vib = (
        0.18 * np.sin(2 * np.pi * fr * t + rng.uniform(0, 2 * np.pi))
        + 0.06 * np.sin(2 * np.pi * 2 * fr * t + rng.uniform(0, 2 * np.pi))
        + 0.03 * np.sin(2 * np.pi * 3 * fr * t + rng.uniform(0, 2 * np.pi))
        + 0.015 * np.sin(2 * np.pi * 4 * fr * t + rng.uniform(0, 2 * np.pi))
        + rng.normal(0.0, 0.035, size=n_samples)
    )

    if fault_type is not None:
        f_impact = (3.585 * fr) if fault_type == "outer_race" else (5.415 * fr)
        period = int(fs / f_impact)
        imp_len = int(0.003 * fs)
        t_imp = np.arange(imp_len) / fs
        fn_res = 3100.0
        zeta = 0.05
        omega_d = 2 * np.pi * fn_res * np.sqrt(1.0 - zeta**2)
        imp_resp = np.exp(-zeta * 2 * np.pi * fn_res * t_imp) * np.sin(omega_d * t_imp)

        # Low-frequency shaft-load modulation & subharmonic imbalance induced by spall
        vib += (
            0.10 * severity * np.sin(2 * np.pi * 0.5 * fr * t + rng.uniform(0, 2 * np.pi))
            + 0.08 * severity * np.sin(2 * np.pi * 1.4 * fr * t + rng.uniform(0, 2 * np.pi))
        )

        idx = rng.randint(0, period)
        while idx < n_samples:
            end = min(idx + imp_len, n_samples)
            amp = severity * (1.2 + 0.3 * np.sin(2 * np.pi * fr * (idx / fs)))
            vib[idx:end] += amp * imp_resp[: end - idx]
            idx += period + rng.randint(-2, 3)

    return vib.astype(np.float32)


def load_mat_files_by_split(
    raw_dir: Path, seed: int = 42
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """
    Loads CWRU .mat files and performs strict file-level train/eval splitting
    to prevent temporal overlap data leakage. Falls back to distinct synthetic
    recordings if .mat files are not present.
    """
    mat_files = sorted(raw_dir.glob("**/*.mat")) if raw_dir.exists() else []
    healthy_files: List[np.ndarray] = []
    fault_files: List[np.ndarray] = []

    for p in mat_files:
        try:
            mat = sio.loadmat(p)
            for k in mat:
                if "DE_time" in k:
                    arr = mat[k].flatten().astype(np.float32)
                    name = p.name.lower()
                    if "normal" in name or "97" in name or "98" in name:
                        healthy_files.append(arr)
                    else:
                        fault_files.append(arr)
                    break
        except Exception:
            continue

    rng = np.random.RandomState(seed)
    if len(healthy_files) >= 2 and len(fault_files) >= 2:
        rng.shuffle(healthy_files)
        rng.shuffle(fault_files)
        h_mid = max(1, len(healthy_files) // 2)
        f_mid = max(1, len(fault_files) // 2)
        return healthy_files[:h_mid], fault_files[:f_mid], healthy_files[h_mid:], fault_files[f_mid:]

    # Distinct file-level synthetic recordings (same nominal shaft speed, distinct seeds)
    train_h = [
        synthesize_bearing_recording(60.0, rpm=1772.0, fault_type=None, seed=seed + 1),
        synthesize_bearing_recording(60.0, rpm=1772.0, fault_type=None, seed=seed + 2),
    ]
    train_f = [
        synthesize_bearing_recording(20.0, rpm=1772.0, fault_type="outer_race", severity=1.15, seed=seed + 3),
        synthesize_bearing_recording(20.0, rpm=1772.0, fault_type="inner_race", severity=1.20, seed=seed + 4),
    ]
    eval_h = [
        synthesize_bearing_recording(60.0, rpm=1772.0, fault_type=None, seed=seed + 101),
        synthesize_bearing_recording(60.0, rpm=1772.0, fault_type=None, seed=seed + 102),
    ]
    eval_f = [
        synthesize_bearing_recording(20.0, rpm=1772.0, fault_type="outer_race", severity=1.10, seed=seed + 103),
        synthesize_bearing_recording(20.0, rpm=1772.0, fault_type="inner_race", severity=1.25, seed=seed + 104),
    ]
    return train_h, train_f, eval_h, eval_f


def dual_rate_antialias_resample(raw_windows: np.ndarray, cfg: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies 4th-order Butterworth anti-aliasing filters and decimates raw 12 kHz
    windows into Tier-1 (100 Hz, 25 samples) and Tier-2 (4,000 Hz, 1,000 samples).
    """
    sig_cfg = cfg["signal"]
    raw_fs = sig_cfg["raw_fs_hz"]
    t1_factor = raw_fs // sig_cfg["tier1_fs_hz"]
    t2_factor = raw_fs // sig_cfg["tier2_fs_hz"]

    sos_t1 = signal.butter(4, sig_cfg["tier1_lpf_cutoff_hz"], btype="low", fs=raw_fs, output="sos")
    sos_t2 = signal.butter(4, sig_cfg["tier2_lpf_cutoff_hz"], btype="low", fs=raw_fs, output="sos")

    t1_filtered = signal.sosfilt(sos_t1, raw_windows, axis=1)
    t2_filtered = signal.sosfilt(sos_t2, raw_windows, axis=1)

    t1_windows = t1_filtered[:, ::t1_factor].astype(np.float32)
    t2_windows = t2_filtered[:, ::t2_factor].astype(np.float32)
    return t1_windows, t2_windows


def compute_tkeo_features(t1_windows: np.ndarray) -> np.ndarray:
    """
    Computes 3-sample TKEO Psi(x_n) = x_n^2 - x_{n-1}*x_{n+1} on 100 Hz windows
    and extracts [Mean, Variance, Kurtosis, Crest Factor].
    """
    psi = np.zeros_like(t1_windows)
    psi[:, 1:-1] = t1_windows[:, 1:-1] ** 2 - t1_windows[:, :-2] * t1_windows[:, 2:]
    psi[:, 0] = psi[:, 1]
    psi[:, -1] = psi[:, -2]

    mean_v = np.mean(psi, axis=1)
    var_v = np.var(psi, axis=1)
    std_v = np.sqrt(var_v) + 1e-9
    kurt_v = np.mean((psi - mean_v[:, None]) ** 4, axis=1) / (std_v ** 4)
    rms_v = np.sqrt(np.mean(psi ** 2, axis=1)) + 1e-9
    crest_v = np.max(np.abs(psi), axis=1) / rms_v

    return np.column_stack([mean_v, var_v, kurt_v, crest_v]).astype(np.float32)


def build_imbalanced_stream(
    healthy_recordings: List[np.ndarray],
    fault_recordings: List[np.ndarray],
    total_windows: int,
    cfg: Dict,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Segments recordings into 0.25s windows and builds a continuous stream with
    99.9% healthy windows and <0.1% injected fault bursts (5-15 consecutive windows).
    """
    rng = np.random.RandomState(seed)
    sig_cfg = cfg["signal"]
    stream_cfg = cfg["stream"]
    w_samples = int(sig_cfg["raw_fs_hz"] * sig_cfg["window_duration_sec"])

    h_wins = np.concatenate([rec[: (len(rec) // w_samples) * w_samples].reshape(-1, w_samples) for rec in healthy_recordings], axis=0)
    f_wins = np.concatenate([rec[: (len(rec) // w_samples) * w_samples].reshape(-1, w_samples) for rec in fault_recordings], axis=0)

    labels = np.zeros(total_windows, dtype=np.int64)
    raw_stream = np.zeros((total_windows, w_samples), dtype=np.float32)

    target_faults = max(stream_cfg["burst_min_windows"], int(total_windows * stream_cfg["fault_ratio"]))
    bursts = []
    allocated = 0
    centers = [int(total_windows * 0.35), int(total_windows * 0.75)]
    for c in centers:
        if allocated >= target_faults:
            break
        b_len = int(rng.randint(stream_cfg["burst_min_windows"], stream_cfg["burst_max_windows"] + 1))
        b_start = max(10, min(total_windows - b_len - 10, c + int(rng.randint(-40, 41))))
        labels[b_start : b_start + b_len] = 1
        bursts.append({"start": b_start, "end": b_start + b_len, "length": b_len})
        allocated += b_len

    for i in range(total_windows):
        if labels[i] == 0:
            raw_stream[i] = h_wins[rng.randint(0, len(h_wins))]
        else:
            raw_stream[i] = f_wins[rng.randint(0, len(f_wins))]

    meta = {
        "total_windows": total_windows,
        "fault_windows": int(labels.sum()),
        "fault_pct": float(labels.mean() * 100.0),
        "bursts": bursts,
    }
    return raw_stream, labels, meta


def run_preprocessing(out_dir: Optional[Path] = None, config_path: Optional[Path] = None) -> Path:
    cfg = load_cmdp_config(config_path)
    base_dir = Path(__file__).resolve().parents[1]
    raw_dir = base_dir / "data" / "raw"
    out_dir = out_dir or (base_dir / "data" / "processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    seed = cfg["stream"]["file_split_seed"]
    tr_h, tr_f, ev_h, ev_f = load_mat_files_by_split(raw_dir, seed=seed)

    for split_name, h_list, f_list, n_win, sp_seed in [
        ("train", tr_h, tr_f, cfg["stream"]["train_windows"], seed),
        ("eval", ev_h, ev_f, cfg["stream"]["eval_windows"], seed + 999),
    ]:
        raw_w, labels, meta = build_imbalanced_stream(h_list, f_list, n_win, cfg, seed=sp_seed)
        t1_w, t2_w = dual_rate_antialias_resample(raw_w, cfg)
        tkeo = compute_tkeo_features(t1_w)

        np.savez_compressed(
            out_dir / f"{split_name}_stream.npz",
            tier1=t1_w,
            tier2=t2_w,
            tkeo=tkeo,
            labels=labels,
        )
        with open(out_dir / f"{split_name}_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        print(f"[preprocess_cwru] Saved {split_name}_stream.npz: {n_win} windows ({meta['fault_windows']} fault, {meta['fault_pct']:.3f}%)")

    return out_dir


if __name__ == "__main__":
    run_preprocessing()
