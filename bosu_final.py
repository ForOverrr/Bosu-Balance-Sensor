

import os
import sys
import socket
import csv
import datetime
import threading
import time
import queue
import subprocess
import math
import glob
import json
from typing import Any, Dict, List, Optional, Tuple, TextIO, cast

import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import pandas as pd

from scipy.signal import butter, filtfilt, welch

import matplotlib
matplotlib.use("Agg")  # headless-safe for PDF generation
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

# ============================ Constants ============================
DEFAULT_PORT = 1399
HEADER = [
    "Receiving time",
    "AccelerationX", "AccelerationY", "AccelerationZ",
    "Angular VelocityX", "Angular VelocityY", "Angular VelocityZ",
    "AngleX", "AngleY", "AngleZ"
]
ANGLE_COLS = ["AngleX", "AngleY", "AngleZ"]
GYRO_COLS = ["Angular VelocityX", "Angular VelocityY", "Angular VelocityZ"]
ACC_COLS = ["AccelerationX", "AccelerationY", "AccelerationZ"]
TIME_COL = "Receiving time"
METRICS = ["PL_rad", "SA_rad2", "MAV_dps", "RMS_rad", "Jerk_norm", "F50_Hz"]

# ============================ Small helpers ============================
def now_iso() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

def _is_float(x: str) -> bool:
    try:
        float(x)
        return True
    except Exception:
        return False

def _parse_kv_pairs(parts: List[str]) -> Optional[List[Any]]:
    kv: Dict[str, float] = {}
    for p in parts:
        if ":" in p:
            k, v = p.split(":", 1)
            k = k.strip()
            v = v.strip().replace("\t", "").replace("°/s", "").replace("deg", "").replace("g", "")
            if _is_float(v):
                kv[k] = float(v)
    fields = [
        kv.get("AccelerationX"), kv.get("AccelerationY"), kv.get("AccelerationZ"),
        kv.get("Angular VelocityX"), kv.get("Angular VelocityY"), kv.get("Angular VelocityZ"),
        kv.get("AngleX"), kv.get("AngleY"), kv.get("AngleZ"),
    ]
    if all(x is not None for x in fields):
        fl: List[float] = [float(x) for x in fields]  # type: ignore[arg-type]
        return [now_iso()] + fl
    return None

def parse_wt901_line(line_bytes: bytes) -> Optional[List[Any] | str]:
    s = line_bytes.decode("utf-8", errors="ignore").strip()
    if not s:
        return None
    low = s.lower()
    if ("accelerationx" in low and "anglex" in low) or low.startswith("receiving time"):
        return "HEADER"
    s = s.replace("\t", ",")
    parts = [p.strip() for p in s.split(",") if p.strip()]

    # Try key:value format
    kv_try = _parse_kv_pairs(parts)
    if kv_try is not None:
        return kv_try

    # Try "timestamp, numbers..."
    if parts and not _is_float(parts[0]):
        nums = [p for p in parts[1:] if _is_float(p)]
        if len(nums) >= 9:
            return [parts[0]] + [float(x) for x in nums[:9]]

    # Try just numbers (no timestamp)
    nums2 = [p for p in parts if _is_float(p)]
    if len(nums2) >= 9:
        return [now_iso()] + [float(x) for x in nums2[:9]]

    return None

def open_csv(path: str) -> Tuple[TextIO, Any]:
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    f: TextIO = open(path, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(HEADER)
    return f, w

def load_calibration(calib_dir: Optional[str]) -> Optional[Dict[str, Dict[str, float]]]:
    candidates: List[str] = []
    if calib_dir:
        candidates.append(os.path.join(calib_dir, "calibration.json"))
    candidates.append(os.path.join(os.getcwd(), "calibration.json"))
    for p in candidates:
        if os.path.exists(p):
            try:
                return json.load(open(p, "r", encoding="utf-8"))
            except Exception:
                pass
    return None

def apply_calibration(df: pd.DataFrame, calib: Optional[Dict[str, Dict[str, float]]]) -> None:
    if not calib:
        return
    try:
        accb = calib.get("acc_bias", {})
        gyb = calib.get("gyro_bias", {})
        for axis, k in zip(("X", "Y", "Z"), ("x", "y", "z")):
            gcol = f"Angular Velocity{axis}"
            acol = f"Acceleration{axis}"
            if gcol in df.columns and k in gyb:
                df[gcol] = pd.to_numeric(df[gcol], errors="coerce") - float(gyb[k])
            if acol in df.columns and k in accb:
                df[acol] = pd.to_numeric(df[acol], errors="coerce") - float(accb[k])
    except Exception:
        pass

# ============================ Recorder ============================
class TrialRecorder(threading.Thread):
    def __init__(self, bind_ip: str, port: int, duration: int,
                 out_csv: str, preview_queue: "queue.Queue", stop_flag: threading.Event,
                 display_label: str = ""):
        super().__init__(daemon=True)
        self.bind_ip = bind_ip
        self.port = int(port)
        self.duration = int(duration)
        self.out_csv = out_csv
        self.preview_queue = preview_queue
        self.stop_flag = stop_flag
        self.rows_written = 0
        self.display_label = display_label
        self._last_remaining = -1

    def run(self) -> None:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self.bind_ip, self.port))
            sock.settimeout(1.0)
        except OSError as e:
            self.preview_queue.put(("status", f"❌ Could not bind {self.bind_ip}:{self.port} (busy?) {e}"))
            return
        f, w = open_csv(self.out_csv)
        deadline = time.monotonic() + float(self.duration)
        self.preview_queue.put(("status", f"📡 Recording to {self.out_csv} for {self.duration}s…"))
        try:
            while time.monotonic() < deadline and not self.stop_flag.is_set():
                try:
                    data, _ = sock.recvfrom(4096)
                except socket.timeout:
                    data = None  # still tick countdown
                # --- countdown tick (once per second) ---
                remaining = max(0, int(math.ceil(deadline - time.monotonic())))
                if remaining != self._last_remaining:
                    label = f"{self.display_label} • {remaining}s remaining" if self.display_label else f"{remaining}s remaining"
                    self.preview_queue.put(("count", label))
                    self._last_remaining = remaining
                # ---------------------------------------
                row = parse_wt901_line(data) if data else None
                if not row or row == "HEADER":
                    continue
                if len(row) >= 10:
                    ts = str(row[0])
                    vals = [float(row[i]) for i in range(1, 10)]
                    w.writerow([ts] + vals)
                    self.rows_written += 1
                    try:
                        ax, ay, az = float(vals[0]), float(vals[1]), float(vals[2])
                        gx, gy, gz = float(vals[3]), float(vals[4]), float(vals[5])
                        rx, ry, rz = float(vals[6]), float(vals[7]), float(vals[8])
                        self.preview_queue.put(("sample", rx, ry, rz, gx, gy, gz, ax, ay, az))
                    except Exception:
                        pass
        finally:
            f.close()
            sock.close()
            self.preview_queue.put(("count", ""))  # clear timer
            self.preview_queue.put(("status", f"💾 Saved {self.rows_written} rows to {self.out_csv}"))

# ============================ Calibration ============================
class Calibrator(threading.Thread):
    def __init__(self, bind_ip: str, port: int, seconds: int,
                 out_path: str, ui_queue: "queue.Queue", stop_flag: threading.Event):
        super().__init__(daemon=True)
        self.bind_ip = bind_ip
        self.port = int(port)
        self.seconds = int(seconds)
        self.out_path = out_path
        self.ui_queue = ui_queue
        self.stop_flag = stop_flag

    def run(self) -> None:
        self.ui_queue.put(("status", "🧭 Calibration: keep sensor flat & completely still…"))
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self.bind_ip, self.port))
            sock.settimeout(1.0)
        except OSError as e:
            self.ui_queue.put(("status", f"❌ Could not bind {self.bind_ip}:{self.port} for calibration. {e}"))
            return
        accs: List[Tuple[float, float, float]] = []
        gxs: List[float] = []
        gys: List[float] = []
        gzs: List[float] = []
        t0 = time.monotonic()
        n = 0
        while (time.monotonic() - t0) < float(self.seconds) and not self.stop_flag.is_set():
            try:
                data, _ = sock.recvfrom(4096)
            except socket.timeout:
                continue
            row = parse_wt901_line(data)
            if not row or row == "HEADER":
                continue
            try:
                ax, ay, az = float(row[1]), float(row[2]), float(row[3])
                gx, gy, gz = float(row[4]), float(row[5]), float(row[6])
            except Exception:
                continue
            accs.append((ax, ay, az))
            gxs.append(gx)
            gys.append(gy)
            gzs.append(gz)
            n += 1
            if n % 50 == 0:
                self.ui_queue.put(("status", f"Calibrating… collected {n} samples"))
        sock.close()
        if n < 50:
            self.ui_queue.put(("status", "⚠️ Not enough samples; keep it still and try again."))
            return
        import statistics as st
        Ax0 = (st.mean([c[0] for c in accs]),
               st.mean([c[1] for c in accs]),
               st.mean([c[2] for c in accs]))
        G0 = (st.mean(gxs), st.mean(gys), st.mean(gzs))
        cal = {
            "acc_bias": {"x": float(Ax0[0]), "y": float(Ax0[1]), "z": float(Ax0[2])},
            "gyro_bias": {"x": float(G0[0]), "y": float(G0[1]), "z": float(G0[2])}
        }
        folder = os.path.dirname(self.out_path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(self.out_path, "w", encoding="utf-8") as f:
            json.dump(cal, f, indent=2)
        acc_mag = float(np.mean([math.sqrt(ax*ax + ay*ay + az*az) for ax, ay, az in accs]))
        gyro_abs = float((abs(G0[0]) + abs(G0[1]) + abs(G0[2])) / 3.0)
        self.ui_queue.put(("status", f"✅ Calibration saved: {self.out_path}"))
        self.ui_queue.put(("status", f"   Avg |Acc| ≈ {acc_mag:.3f} g (target ~1.00), Avg gyro bias ≈ {gyro_abs:.3f} °/s"))

# ============================ Analysis ============================
def estimate_fs(t_series: pd.Series) -> float:
    """Estimate sampling rate from timestamps."""
    try:
        t_coerced = pd.to_datetime(pd.Series(t_series), errors="coerce")
        t = pd.Series(t_coerced).dropna()
        if len(t) < 3:
            return 100.0
        t_ns = t.astype("int64", copy=False).to_numpy()
        dt = np.diff(t_ns) / 1e9  # seconds
        dt = dt[dt > 0]
        if len(dt) == 0:
            return 100.0
        med = float(np.median(dt))
        return float(round(1.0 / med)) if med > 0 else 100.0
    except Exception:
        return 100.0

def lpf_sig(x: np.ndarray | None, fs: float, fc: float = 5.0, order: int = 4) -> np.ndarray:
    """
    Low-pass Butterworth filter with strict typing and safety guards.
    """
    try:
        if x is None:
            return np.array([], dtype=float)
        x = np.asarray(x, dtype=float).ravel()
        n = x.size
        if n == 0:
            return x
        if fs is None or fs <= 2.2:
            return x
        nyq = float(fs) / 2.0
        fc2 = min(float(fc), nyq - 1e-6)
        if fc2 <= 0.0:
            return x
        b_a: Tuple[np.ndarray, np.ndarray] = cast(
            Tuple[np.ndarray, np.ndarray],
            butter(int(order), fc2 / nyq, btype="low", output="ba")
        )
        b, a = b_a
        padlen = 3 * max(len(a), len(b))
        if n <= padlen:
            return x
        return filtfilt(b, a, x)
    except Exception:
        return x

def trim_edges(arr: np.ndarray, fs: float, seconds: float = 2.0) -> np.ndarray:
    ntrim = int(seconds * float(fs))
    if len(arr) <= 2 * ntrim:
        return arr.copy()
    return arr[ntrim:-ntrim]

def detrended_roll_pitch(df: pd.DataFrame, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    ang = df[ANGLE_COLS].to_numpy()
    roll_raw = np.deg2rad(ang[:, 0].astype(float, copy=False))
    pitch_raw = np.deg2rad(ang[:, 1].astype(float, copy=False))
    roll_u, pitch_u = np.unwrap(roll_raw), np.unwrap(pitch_raw)
    roll_f, pitch_f = lpf_sig(roll_u, fs), lpf_sig(pitch_u, fs)
    roll, pitch = roll_f - float(np.median(roll_f)), pitch_f - float(np.median(pitch_f))
    roll, pitch = trim_edges(roll, fs), trim_edges(pitch, fs)
    return roll, pitch

def sway_features(df: pd.DataFrame, fs: Optional[float] = None) -> Dict[str, Any]:
    fs2 = float(fs) if fs is not None else (estimate_fs(df[TIME_COL]) if TIME_COL in df.columns else 100.0)
    for c in ANGLE_COLS + GYRO_COLS + ACC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=ANGLE_COLS + GYRO_COLS)
    if len(df) < 10:
        return {
            "fs_Hz": float(fs2),
            "n_samples_used": float(len(df)),
            "PL_rad": float("nan"),
            "SA_rad2": float("nan"),
            "MAV_dps": float("nan"),
            "RMS_rad": float("nan"),
            "Jerk_norm": float("nan"),
            "F50_Hz": float("nan"),
            "error": "Too few samples",
        }

    roll, pitch = detrended_roll_pitch(df, fs2)
    gx = trim_edges(df[GYRO_COLS[0]].to_numpy(dtype=float, copy=False), fs2)
    gy = trim_edges(df[GYRO_COLS[1]].to_numpy(dtype=float, copy=False), fs2)
    n = int(min(len(roll), len(pitch), len(gx), len(gy)))
    if n < 5:
        return {
            "fs_Hz": float(fs2),
            "n_samples_used": float(n),
            "PL_rad": float("nan"),
            "SA_rad2": float("nan"),
            "MAV_dps": float("nan"),
            "RMS_rad": float("nan"),
            "Jerk_norm": float("nan"),
            "F50_Hz": float("nan"),
            "error": "Too few samples",
        }

    roll, pitch, gx, gy = roll[:n], pitch[:n], gx[:n], gy[:n]
    dr, dp = np.diff(roll), np.diff(pitch)
    PL = float(np.sum(np.sqrt(dr*dr + dp*dp)))

    X = np.vstack([roll, pitch])
    C = np.cov(X)
    vals = np.clip(np.real(np.linalg.eigvals(C)), 0, None)
    SA = float(2 * np.pi * (1.96**2) * math.sqrt(float(vals[0]) * float(vals[1]))) if vals.size >= 2 else float("nan")

    MAV = float(np.mean(np.sqrt(gx*gx + gy*gy)))
    RMS = float(np.sqrt(np.mean(roll*roll + pitch*pitch)))

    dt = 1.0 / float(fs2)
    if n > 4:
        ar = np.diff(np.diff(roll)) / (dt**2)
        ap = np.diff(np.diff(pitch)) / (dt**2)
        Jerk = float((np.sum(np.abs(ar)) + np.sum(np.abs(ap))) * dt / ((n * dt) ** 2))
    else:
        Jerk = float("nan")

    try:
        nseg = int(min(1024, max(256, 2 ** int(np.floor(np.log2(len(roll)))))))
        f1, P1 = welch(roll, fs=float(fs2), nperseg=nseg)
        f2, P2 = welch(pitch, fs=float(fs2), nperseg=nseg)
        P = P1 + P2
        F50 = float(f1[np.searchsorted(np.cumsum(P) / np.sum(P), 0.5)]) if np.sum(P) > 0 else float("nan")
    except Exception:
        F50 = float("nan")

    return {
        "fs_Hz": float(fs2),
        "n_samples_used": float(n),
        "PL_rad": PL,
        "SA_rad2": SA,
        "MAV_dps": MAV,
        "RMS_rad": RMS,
        "Jerk_norm": Jerk,
        "F50_Hz": F50
    }

def aggregate(rows: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.DataFrame(rows)
    agg = df.groupby("condition", dropna=False).agg(
        n_trials=("file", "count"),
        **{f"mean_{m}": (m, "mean") for m in METRICS},
        **{f"sd_{m}": (m, "std") for m in METRICS},
    ).reset_index()
    return df, agg

def compute_indices(agg_df: pd.DataFrame) -> pd.DataFrame:
    def get(cond: str, m: str) -> float:
        row = agg_df[agg_df["condition"] == cond]
        return float(row.iloc[0][f"mean_{m}"]) if not row.empty else float("nan")
    return pd.DataFrame([
        {"metric": "Romberg_PL (both_EC/both_EO)", "value": get("both_EC", "PL_rad") / get("both_EO", "PL_rad")},
        {"metric": "Romberg_RMS (both_EC/both_EO)", "value": get("both_EC", "RMS_rad") / get("both_EO", "RMS_rad")},
        {"metric": "SLA_PL%", "value": 100.0 * abs(get("left_EO", "PL_rad") - get("right_EO", "PL_rad")) / np.nanmean([get("left_EO", "PL_rad"), get("right_EO", "PL_rad")])},
        {"metric": "SLA_RMS%", "value": 100.0 * abs(get("left_EO", "RMS_rad") - get("right_EO", "RMS_rad")) / np.nanmean([get("left_EO", "RMS_rad"), get("right_EO", "RMS_rad")])},
    ])

# ---------- Scoring ----------
def _map_linear(x: float, x0: float, x1: float, y0: float, y1: float) -> float:
    if x0 == x1:
        return y0
    t = (x - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)

def score_inverse(value: float, green_hi: float, yellow_hi: float, red_hi: float) -> float:
    if not np.isfinite(value):
        return float("nan")
    if value <= green_hi:
        return 10.0
    if value <= yellow_hi:
        return _map_linear(value, green_hi, yellow_hi, 10.0, 5.0)
    if value <= red_hi:
        return _map_linear(value, yellow_hi, red_hi, 5.0, 0.0)
    return 0.0

def score_romberg(r: float) -> float:
    if not np.isfinite(r):
        return float("nan")
    if 0.9 <= r <= 1.5:
        return 10.0
    if 0.8 <= r < 0.9:
        return _map_linear(r, 0.8, 0.9, 5.0, 10.0)
    if 1.5 < r <= 2.0:
        return _map_linear(r, 1.5, 2.0, 10.0, 5.0)
    return 0.0

def compute_overall_score(agg_df: pd.DataFrame, idx_df: pd.DataFrame) -> Dict[str, Any]:
    def mean_of(cond: str, metric: str) -> float:
        row = agg_df[agg_df["condition"] == cond]
        return float(row.iloc[0][f"mean_{metric}"]) if not row.empty else float("nan")

    PL_bEO = mean_of("both_EO", "PL_rad")
    RMS_bEO = mean_of("both_EO", "RMS_rad")

    rom_pl = idx_df[idx_df["metric"].str.startswith("Romberg_PL")]
    rom_rm = idx_df[idx_df["metric"].str.startswith("Romberg_RMS")]
    sla_pl = idx_df[idx_df["metric"].str.startswith("SLA_PL%")]
    sla_rm = idx_df[idx_df["metric"].str.startswith("SLA_RMS%")]

    Romberg = float(rom_pl.iloc[0]["value"]) if not rom_pl.empty else (float(rom_rm.iloc[0]["value"]) if not rom_rm.empty else float("nan"))
    SLA = float(sla_pl.iloc[0]["value"]) if not sla_pl.empty else (float(sla_rm.iloc[0]["value"]) if not sla_rm.empty else float("nan"))

    s_PL = score_inverse(PL_bEO, 30.0, 70.0, 120.0) if np.isfinite(PL_bEO) else float("nan")
    s_RMS = score_inverse(RMS_bEO, 0.50, 1.00, 1.60) if np.isfinite(RMS_bEO) else float("nan")
    s_SLA = score_inverse(SLA, 10.0, 15.0, 25.0) if np.isfinite(SLA) else float("nan")
    s_ROM = score_romberg(Romberg) if np.isfinite(Romberg) else float("nan")

    base_w = {"PL": 0.4, "RMS": 0.4, "SLA": 0.1, "ROM": 0.1}
    subs = [("PL", s_PL), ("RMS", s_RMS), ("SLA", s_SLA), ("ROM", s_ROM)]
    avail = [(k, v, base_w[k]) for k, v in subs if np.isfinite(v)]
    if not avail:
        overall: Optional[float] = None
        used: Dict[str, float] = {}
    else:
        wsum = float(sum(w for _, _, w in avail))
        overall = float(sum(v * (w / wsum) for _, v, w in avail))
        used = {k: float(w / wsum) for k, _, w in avail}

    return {
        "PL_bEO": PL_bEO, "RMS_bEO": RMS_bEO, "SLA_pct": SLA, "Romberg": Romberg,
        "score_PL": None if not np.isfinite(s_PL) else float(s_PL),
        "score_RMS": None if not np.isfinite(s_RMS) else float(s_RMS),
        "score_SLA": None if not np.isfinite(s_SLA) else float(s_SLA),
        "score_Romberg": None if not np.isfinite(s_ROM) else float(s_ROM),
        "overall_0_10": overall,
        "weights_used": used
    }

def detect_baseline_no_movement(agg_df: pd.DataFrame) -> bool:
    row = agg_df[agg_df["condition"] == "both_EO"]
    if row.empty:
        return False
    pl = float(row.iloc[0].get("mean_PL_rad", float("nan")))
    rms = float(row.iloc[0].get("mean_RMS_rad", float("nan")))
    mav = float(row.iloc[0].get("mean_MAV_dps", float("nan")))
    return (np.isfinite(pl) and pl < 2.0) and (np.isfinite(rms) and rms < 0.05) and (np.isfinite(mav) and mav < 0.1)

# ============================ PDF Report ============================
def _score_color(score: Optional[float]) -> str:
    if score is None:
        return "#95a5a6"  # gray
    return "#2ecc71" if score >= 7 else "#f1c40f" if score >= 4 else "#e74c3c"

from matplotlib.axes import Axes

def _table_cell(ax: Axes, x: float, y: float, w: float, h: float,
                text: str, face: str, color: str = "#000", weight: str = "normal") -> None:
    rect = Rectangle((float(x), float(y)), float(w), float(h), facecolor=face, edgecolor="#dddddd")
    ax.add_patch(rect)
    ax.text(float(x) + float(w)/2.0, float(y) + float(h)/2.0, text, ha="center", va="center",
            fontsize=9, color=color, weight=weight)

def _sec_axis_from_time(series: pd.Series) -> np.ndarray:
    s = pd.Series(series).copy()
    t = pd.to_datetime(s, errors="coerce")
    if t.shape[0] == 0 or (len(t) > 0 and pd.isna(t.iloc[0])):
        return np.arange(int(len(s)), dtype=float)
    dt = (t - t.iloc[0]).dt.total_seconds()
    return dt.to_numpy(dtype=float)

def _moving_rms(x: np.ndarray, win: int) -> np.ndarray:
    win = int(max(1, win))
    k = np.ones(win, dtype=float) / float(win)
    pad = win // 2
    xpad = np.pad(x, pad_width=pad, mode="edge")
    m = np.sqrt(np.convolve(xpad*xpad, k, mode="same"))
    return m[pad: pad + len(x)]

def pdf_report(trial_rows: List[Dict[str, Any]], trials_df: pd.DataFrame,
               agg_df: pd.DataFrame, idx_df: pd.DataFrame, out_pdf: str,
               subject: str = "Athlete", score_info: Optional[Dict[str, Any]] = None) -> str:
    folder = os.path.dirname(out_pdf)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with PdfPages(out_pdf) as pdf:
        # --- Page 1: Summary
        fig = plt.figure(figsize=(11.69, 8.27))  # A4 landscape
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        ax.axis("off")
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        ax.text(0.03, 0.94, "BOSU Balance Report", fontsize=22, weight="bold")
        ax.text(0.03, 0.91, f"{subject} • Generated {ts}", fontsize=10, color="#555")

        s_raw = score_info.get("overall_0_10", None) if score_info else None
        s = float(s_raw) if (s_raw is not None and np.isfinite(s_raw)) else None
        badge = f"{s:.1f} / 10" if s is not None else "N/A"
        rect = Rectangle((0.03, 0.86), 0.14, 0.04, color=_score_color(s))
        ax.add_patch(rect)
        ax.text(0.035, 0.865, "Balance Score:", color="#000", fontsize=12, weight="bold")
        ax.text(0.10, 0.865, badge, color="#000", fontsize=12, weight="bold")

        # Per-Condition means table
        x0, y0, w, h = 0.03, 0.55, 0.94, 0.26
        ax.text(x0, y0 + h + 0.02, "Per-Condition Means", fontsize=14, weight="bold")
        cols = ["Condition", "Trials", "PL", "SA", "MAV", "RMS", "Jerk", "F50"]
        cw = [0.20, 0.08, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10]
        row_h = 0.035
        curr_y = y0 + h - row_h
        x = x0
        for c, ww in zip(cols, cw):
            _table_cell(ax, x, curr_y, ww, row_h, c, "#f5f5f5", weight="bold")
            x += ww
        for _, r in agg_df.iterrows():
            curr_y -= row_h
            x = x0
            vals = [
                str(r["condition"]), str(int(r["n_trials"])),
                f"{float(r['mean_PL_rad']):.2f}", f"{float(r['mean_SA_rad2']):.2f}",
                f"{float(r['mean_MAV_dps']):.2f}", f"{float(r['mean_RMS_rad']):.2f}",
                f"{float(r['mean_Jerk_norm']):.2f}", f"{float(r['mean_F50_Hz']):.2f}",
            ]
            for v, ww in zip(vals, cw):
                _table_cell(ax, x, curr_y, ww, row_h, v, "#ffffff")
                x += ww

        # Indices table
        x0i, y0i, w2, h2 = 0.03, 0.23, 0.94, 0.26
        ax.text(x0i, y0i + h2 + 0.02, "Indices", fontsize=14, weight="bold")
        row_h = 0.035
        curr_y = y0i + h2 - row_h
        _table_cell(ax, x0i, curr_y, 0.70, row_h, "Metric", "#f5f5f5", weight="bold")
        _table_cell(ax, x0i + 0.70, curr_y, 0.24, row_h, "Value", "#f5f5f5", weight="bold")
        for _, r in idx_df.iterrows():
            curr_y -= row_h
            name, v = str(r["metric"]), float(r["value"])
            color = "#2ecc71"
            if "Romberg" in name:
                if not (0.9 <= v <= 1.5):
                    color = "#f1c40f" if (0.8 <= v <= 2.0) else "#e74c3c"
            elif "SLA" in name:
                if v > 15:
                    color = "#e74c3c"
                elif v >= 10:
                    color = "#f1c40f"
            _table_cell(ax, x0i, curr_y, 0.70, row_h, name, "#ffffff")
            _table_cell(ax, x0i + 0.70, curr_y, 0.24, row_h, f"{v:.2f}", color, color="#000")

        if score_info and score_info.get("weights_used"):
            used = ", ".join(f"{k} {(float(w)*100):.0f}%" for k, w in score_info["weights_used"].items())
            ax.text(0.03, 0.18, f"Weights used: {used}", fontsize=9, color="#666")

        pdf.savefig(fig)
        plt.close(fig)

        # --- Pages 2..: Per-trial charts
        for row in trial_rows:
            fpath = str(row["file"])
            cond = str(row["condition"])
            try:
                df = pd.read_csv(fpath)
                fs = estimate_fs(df[TIME_COL]) if TIME_COL in df.columns else 100.0
                apply_calibration(df, load_calibration(os.path.dirname(out_pdf)))
                roll, pitch = detrended_roll_pitch(df, fs)
                n = int(min(len(roll), len(pitch)))
                if n < 5:
                    continue
                tsec = _sec_axis_from_time(df[TIME_COL]) if TIME_COL in df.columns else np.arange(n, dtype=float)/float(fs)
                tsec = trim_edges(tsec, fs)[:n]
                sway = np.sqrt(roll[:n] ** 2 + pitch[:n] ** 2)  # radians
                win = max(1, int(1.0 * float(fs)))  # 1-second moving window
                mRMS = _moving_rms(sway, win)

                good_thr = float(np.nanpercentile(mRMS, 50.0))  # median
                bad_thr = float(np.nanpercentile(mRMS, 90.0))   # top 10%

                fig, ax = plt.subplots(figsize=(11.69, 4.2))
                ax.plot(tsec, sway, lw=1.2)
                ax.set_title(f"Trial: {os.path.basename(fpath)}   |   Condition: {cond}", fontsize=11)
                ax.set_xlabel("Time (s)")
                ax.set_ylabel("Sway magnitude (rad)")
                ax.grid(True, alpha=0.3)

                good_idx = mRMS <= good_thr
                bad_idx = mRMS >= bad_thr
                ax.fill_between(tsec, 0.0, sway, where=good_idx.tolist(), alpha=0.25, label="Better (≤ median mRMS)", color="#2ecc71")
                ax.fill_between(tsec, 0.0, sway, where=bad_idx.tolist(), alpha=0.25, label="Worse (≥ 90th pct mRMS)", color="#e74c3c")

                ax2 = ax.twinx()
                ax2.plot(tsec, mRMS, lw=1.0, alpha=0.7, linestyle="--")
                ax2.set_ylabel("Moving RMS (rad)")
                ax.legend(loc="upper right")

                pdf.savefig(fig)
                plt.close(fig)
            except Exception:
                continue

    return out_pdf

# ============================ Tk App ============================
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("BOSU Balance – WT901 GUI (All-in-One, PDF)")
        self.geometry("1000x700")
        self.minsize(900, 600)
        self.configure(padx=10, pady=10)

        self.stop_flag = threading.Event()
        self.preview_queue: "queue.Queue" = queue.Queue()
        self.session_dir: str = ""  # string to satisfy Pylance for os.path.join
        self.all_rows: List[Dict[str, Any]] = []
        self.auto_report_var = tk.BooleanVar(value=True)

        # --- NEW: manual proceed state ---
        self.manual_mode_var = tk.BooleanVar(value=False)   # Manual start between trials
        self.proceed_event = threading.Event()              # Unblocks trial start

        self._build_controls()
        self._build_preview()
        self._poll_preview_queue()

    def _build_controls(self) -> None:
        frm = ttk.LabelFrame(self, text="Session Setup")
        frm.grid(row=0, column=0, sticky="we", pady=(0, 10))
        self.grid_columnconfigure(0, weight=1)

        ttk.Label(frm, text="Subject:").grid(row=0, column=0, sticky="w", padx=5, pady=5)
        self.subject_var = tk.StringVar(value="Athlete")
        ttk.Entry(frm, textvariable=self.subject_var, width=24).grid(row=0, column=1, sticky="w", padx=5, pady=5)

        ttk.Label(frm, text="Conditions (comma):").grid(row=0, column=2, sticky="e", padx=5, pady=5)
        self.cond_var = tk.StringVar(value="both_EO,both_EC,left_EO,right_EO")
        ttk.Entry(frm, textvariable=self.cond_var, width=50).grid(row=0, column=3, columnspan=3, sticky="we", padx=5, pady=5)

        ttk.Label(frm, text="Trials:").grid(row=1, column=0, sticky="w", padx=5, pady=5)
        self.trials_var = tk.IntVar(value=3)
        ttk.Spinbox(frm, from_=1, to=10, textvariable=self.trials_var, width=6).grid(row=1, column=1, sticky="w", padx=5, pady=5)

        ttk.Label(frm, text="Duration (s):").grid(row=1, column=2, sticky="e", padx=5, pady=5)
        self.duration_var = tk.IntVar(value=30)
        ttk.Spinbox(frm, from_=5, to=600, textvariable=self.duration_var, width=6).grid(row=1, column=3, sticky="w", padx=5, pady=5)

        ttk.Label(frm, text="Rest (s):").grid(row=1, column=4, sticky="e", padx=5, pady=5)
        self.rest_var = tk.IntVar(value=20)
        ttk.Spinbox(frm, from_=0, to=300, textvariable=self.rest_var, width=6).grid(row=1, column=5, sticky="w", padx=5, pady=5)

        ttk.Label(frm, text="Bind IP:").grid(row=2, column=0, sticky="w", padx=5, pady=5)
        self.bind_var = tk.StringVar(value="0.0.0.0")
        ttk.Entry(frm, textvariable=self.bind_var, width=14).grid(row=2, column=1, sticky="w", padx=5, pady=5)

        ttk.Label(frm, text="UDP Port:").grid(row=2, column=2, sticky="e", padx=5, pady=5)
        self.port_var = tk.IntVar(value=DEFAULT_PORT)
        ttk.Entry(frm, textvariable=self.port_var, width=10).grid(row=2, column=3, sticky="w", padx=5, pady=5)

        self.auto_chk = ttk.Checkbutton(frm, text="Auto-generate PDF when session ends", variable=self.auto_report_var)
        self.auto_chk.grid(row=2, column=4, columnspan=2, sticky="w", padx=5, pady=5)

        btnfrm = ttk.Frame(frm)
        btnfrm.grid(row=3, column=0, columnspan=6, sticky="we", padx=5, pady=(8, 5))
        btnfrm.columnconfigure((0, 1, 2, 3, 4), weight=1)
        ttk.Button(btnfrm, text="Calibrate (10s still)", command=self.calibrate).grid(row=0, column=0, sticky="we", padx=4)
        ttk.Button(btnfrm, text="Start Session", command=self.start_session).grid(row=0, column=1, sticky="we", padx=4)
        ttk.Button(btnfrm, text="Stop", command=self.stop_session).grid(row=0, column=2, sticky="we", padx=4)
        ttk.Button(btnfrm, text="Analyze & PDF Report", command=self.analyze_and_report).grid(row=0, column=3, sticky="we", padx=4)
        ttk.Button(btnfrm, text="Open Session Folder", command=self.open_session_folder).grid(row=0, column=4, sticky="we", padx=4)

        # --- NEW: Manual proceed controls (separate row to avoid grid clashes)
        self.manual_chk = ttk.Checkbutton(btnfrm, text="Manual proceed between trials", variable=self.manual_mode_var)
        self.manual_chk.grid(row=1, column=0, columnspan=2, sticky="w", padx=4, pady=(6, 2))

        self.proceed_btn = ttk.Button(btnfrm, text="Proceed Now", command=self.proceed_now, state="disabled")
        self.proceed_btn.grid(row=1, column=2, sticky="we", padx=4, pady=(6, 2))

    def _build_preview(self) -> None:
        frm = ttk.LabelFrame(self, text="Live Preview & Log")
        frm.grid(row=1, column=0, sticky="nsew")
        self.grid_rowconfigure(1, weight=1)

        self.live_vars = {
            "ang": tk.StringVar(value="Angle (deg)  X: --  Y: --  Z: --"),
            "gyro": tk.StringVar(value="Gyro (°/s)   X: --  Y: --  Z: --"),
            "acc": tk.StringVar(value="Acc (g)      X: --  Y: --  Z: --"),
            "status": tk.StringVar(value="Status: idle"),
            "countdown": tk.StringVar(value="")
        }
        ttk.Label(frm, textvariable=self.live_vars["ang"]).pack(anchor="w", padx=8, pady=(6, 2))
        ttk.Label(frm, textvariable=self.live_vars["gyro"]).pack(anchor="w", padx=8, pady=2)
        ttk.Label(frm, textvariable=self.live_vars["acc"]).pack(anchor="w", padx=8, pady=2)
        ttk.Label(frm, textvariable=self.live_vars["status"], font=("Segoe UI", 10, "italic")).pack(anchor="w", padx=8, pady=(6, 2))
        ttk.Label(frm, textvariable=self.live_vars["countdown"], font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=8, pady=(0, 8))
        self.log = tk.Text(frm, height=14, wrap="word")
        self.log.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.log.configure(state="disabled")

    # ---------- Session control ----------
    def append_log(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def calibrate(self) -> None:
        if hasattr(self, "runner") and getattr(self, "runner", None) and self.runner.is_alive():
            messagebox.showwarning("Busy", "Stop the current session before calibrating.")
            return
        calib_dir = self.session_dir if self.session_dir else os.getcwd()
        outp = os.path.join(calib_dir, "calibration.json")
        self.append_log("🧭 Calibration starting: keep the sensor flat & perfectly still for ~10 seconds.")
        self.stop_flag.clear()
        self.cal_worker = Calibrator(
            self.bind_var.get().strip() or "0.0.0.0",
            int(self.port_var.get()), 10, outp,
            self.preview_queue, self.stop_flag
        )
        self.cal_worker.start()

    def start_session(self) -> None:
        if hasattr(self, "runner") and getattr(self, "runner", None) and self.runner.is_alive():
            messagebox.showwarning("Busy", "A session is already running.")
            return
        subject = self.subject_var.get().strip() or "Athlete"
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.session_dir = os.path.join("logs", f"{subject}_{timestamp}")
        os.makedirs(self.session_dir, exist_ok=True)

        conds = [c.strip() for c in self.cond_var.get().split(",") if c.strip()]
        if not conds:
            messagebox.showerror("No conditions", "Please enter at least one condition.")
            return
        cfg = dict(
            subject=subject,
            bind=self.bind_var.get().strip() or "0.0.0.0",
            port=int(self.port_var.get()),
            duration=int(self.duration_var.get()),
            rest=int(self.rest_var.get()),
            trials=int(self.trials_var.get()),
            conditions=conds
        )
        self.all_rows = []
        self.stop_flag.clear()
        self.proceed_event.clear()
        self.preview_queue.put(("proceed_disable",))  # ensure disabled at start
        self.runner = threading.Thread(target=self._run_session_thread, args=(cfg,), daemon=True)
        self.runner.start()
        self.append_log(f"📁 Session folder: {self.session_dir}")
        self.live_vars["status"].set("Status: session running…")

    def stop_session(self) -> None:
        self.stop_flag.set()
        self.proceed_event.set()  # unblock if waiting
        self.live_vars["status"].set("Status: stop requested ⚠️")
        self.append_log("⚠️ Stop requested — will finish current trial then stop.")

    def open_session_folder(self) -> None:
        if not self.session_dir or not os.path.isdir(self.session_dir):
            messagebox.showinfo("Open Folder", "No session folder yet. Start a session first.")
            return
        if sys.platform.startswith("win"):
            os.startfile(self.session_dir)
        elif sys.platform == "darwin":
            subprocess.call(["open", self.session_dir])
        else:
            subprocess.call(["xdg-open", self.session_dir])

    def proceed_now(self) -> None:
        self.proceed_event.set()

    def _run_session_thread(self, cfg: Dict[str, Any]) -> None:
        try:
            for cond in cfg["conditions"]:
                if self.stop_flag.is_set():
                    break
                cond_dir = os.path.join(self.session_dir, cond)
                os.makedirs(cond_dir, exist_ok=True)
                self.append_log(f"\n===== Condition: {cond} =====")
                for t in range(1, int(cfg["trials"]) + 1):
                    if self.stop_flag.is_set():
                        break

                    label = f"{cond} Trial {t}/{cfg['trials']}"

                    # ---- Pre-trial gating: manual or timed countdown
                    if self.manual_mode_var.get():
                        # Manual start: wait for button press
                        self.preview_queue.put(("count", f"Ready: {label} — press Proceed"))
                        self.preview_queue.put(("status", "⏸ Waiting for manual proceed…"))
                        self.preview_queue.put(("proceed_enable",))
                        self.proceed_event.clear()
                        while not self.stop_flag.is_set() and not self.proceed_event.is_set():
                            time.sleep(0.05)
                        self.preview_queue.put(("proceed_disable",))
                        if self.stop_flag.is_set():
                            break
                        self.preview_queue.put(("count", f"{label} • {int(cfg['duration'])}s remaining"))
                    else:
                        # Original 3-2-1 countdown
                        for i in range(3, 0, -1):
                            if self.stop_flag.is_set():
                                break
                            self.preview_queue.put(("count", f"Starting {label} in {i}…"))
                            time.sleep(1)
                        self.preview_queue.put(("count", f"{label} • {int(cfg['duration'])}s remaining"))

                    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    out_csv = os.path.join(cond_dir, f"{stamp}_{cond}_trial{t}.csv")

                    rec = TrialRecorder(cfg["bind"], int(cfg["port"]), int(cfg["duration"]),
                                        out_csv, self.preview_queue, self.stop_flag,
                                        display_label=label)
                    rec.start()
                    while rec.is_alive():
                        if self.stop_flag.is_set():
                            break
                        time.sleep(0.1)
                    self.append_log(f"Saved: {out_csv}")

                    # Trial-level quick analysis for log + summary rows
                    try:
                        df = pd.read_csv(out_csv)
                        apply_calibration(df, load_calibration(self.session_dir))
                        feats = sway_features(df)
                        self.all_rows.append({"file": out_csv, "condition": cond, **feats})
                        self.append_log(f"→ PL={float(feats.get('PL_rad', float('nan'))):.2f}  RMS={float(feats.get('RMS_rad', float('nan'))):.2f}")
                    except Exception as e:
                        self.append_log(f"[warn] Analysis failed for {out_csv}: {e}")

                    if self.stop_flag.is_set():
                        break

                    # Between-trial spacing: manual wait or timed rest
                    if t < int(cfg["trials"]):
                        if self.manual_mode_var.get():
                            # Wait for next proceed
                            self.preview_queue.put(("count", f"Next: {cond} Trial {t+1}/{cfg['trials']} — press Proceed"))
                            self.preview_queue.put(("status", "⏸ Waiting for manual proceed…"))
                            self.preview_queue.put(("proceed_enable",))
                            self.proceed_event.clear()
                            while not self.stop_flag.is_set() and not self.proceed_event.is_set():
                                time.sleep(0.05)
                            self.preview_queue.put(("proceed_disable",))
                            self.preview_queue.put(("count", ""))  # will be replaced by next trial's timer
                        else:
                            # Timed rest
                            for i in range(int(cfg["rest"]), 0, -1):
                                if self.stop_flag.is_set():
                                    break
                                self.preview_queue.put(("count", f"Rest {i}s"))
                                time.sleep(1)
                            self.preview_queue.put(("count", ""))

            self.preview_queue.put(("status", "✅ Session complete." if not self.stop_flag.is_set() else "⏹ Session stopped."))
        except Exception as e:
            self.preview_queue.put(("status", f"❌ Error: {e}"))
        finally:
            if self.auto_report_var.get() and not self.stop_flag.is_set():
                self._analyze_and_report_impl()

    # ---------- Analyze & PDF ----------
    def analyze_and_report(self) -> None:
        if not self.session_dir or not os.path.isdir(self.session_dir):
            messagebox.showerror("No session", "No session folder found. Start a session first.")
            return
        self._analyze_and_report_impl()
        messagebox.showinfo("Done", "Analysis & PDF report created in the session folder.")

    def _analyze_and_report_impl(self) -> None:
        if not self.all_rows:
            # try to load any CSVs found in the session folder
            for cond_dir in sorted(glob.glob(os.path.join(self.session_dir, "*"))):
                if os.path.isdir(cond_dir):
                    for f in sorted(glob.glob(os.path.join(cond_dir, "*_trial*.csv"))):
                        try:
                            df = pd.read_csv(f)
                            apply_calibration(df, load_calibration(self.session_dir))
                            cond = os.path.basename(os.path.dirname(f))
                            feats = sway_features(df)
                            self.all_rows.append({"file": f, "condition": cond, **feats})
                        except Exception as e:
                            self.append_log(f"[warn] Could not analyze {f}: {e}")
        if not self.all_rows:
            self.append_log("Nothing to analyze.")
            return

        trials_df, agg_df = aggregate(self.all_rows)
        idx_df = compute_indices(agg_df)
        score_info = compute_overall_score(agg_df, idx_df)
        if detect_baseline_no_movement(agg_df):
            score_info["overall_0_10"] = 10.0
            self.append_log("ℹ️ Baseline detected (board still) → forcing score to 10/10.")

        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        trials_csv = os.path.join(self.session_dir, f"{stamp}_trials_summary.csv")
        combined_csv = os.path.join(self.session_dir, f"{stamp}_combined_results.csv")
        report_pdf = os.path.join(self.session_dir, f"{stamp}_report.pdf")

        trials_df.to_csv(trials_csv, index=False)
        agg_df.to_csv(combined_csv, index=False)
        with open(combined_csv, "a", encoding="utf-8") as f:
            f.write("\n")
            idx_df.to_csv(f, index=False)
            f.write("\nmetric,value\n")
            overall = score_info.get("overall_0_10", None)
            if overall is not None:
                f.write(f"BalanceScore_0_10,{float(overall):.3f}\n")
            else:
                f.write("BalanceScore_0_10,NA\n")

        pdf_report(self.all_rows, trials_df, agg_df, idx_df, report_pdf,
                   subject=self.subject_var.get().strip() or "Athlete",
                   score_info=score_info)

        if score_info.get("overall_0_10") is not None:
            self.append_log(f"⭐ Balance Score: {float(score_info['overall_0_10']):.2f} / 10")
        else:
            self.append_log("⭐ Balance Score: N/A (not enough components)")
        self.append_log(f"\n📊 Saved analysis:\n- {trials_csv}\n- {combined_csv}\n- {report_pdf}")

    # ---------- Live preview pump ----------
    def _poll_preview_queue(self) -> None:
        try:
            while True:
                kind, *rest = self.preview_queue.get_nowait()
                if kind == "sample":
                    rx, ry, rz, gx, gy, gz, ax, ay, az = [float(x) for x in rest]
                    self.live_vars["ang"].set(f"Angle (deg)  X:{rx:6.2f}  Y:{ry:6.2f}  Z:{rz:6.2f}")
                    self.live_vars["gyro"].set(f"Gyro (°/s)   X:{gx:6.2f}  Y:{gy:6.2f}  Z:{gz:6.2f}")
                    self.live_vars["acc"].set(f"Acc (g)      X:{ax:6.3f}  Y:{ay:6.3f}  Z:{az:6.3f}")
                elif kind == "status":
                    self.live_vars["status"].set(f"Status: {str(rest[0])}")
                    self.append_log(str(rest[0]))
                elif kind == "count":
                    self.live_vars["countdown"].set(str(rest[0]))
                elif kind == "proceed_enable":
                    self.proceed_btn.configure(state="normal")
                elif kind == "proceed_disable":
                    self.proceed_btn.configure(state="disabled")
                self.preview_queue.task_done()
        except queue.Empty:
            pass
        self.after(50, self._poll_preview_queue)

# ============================ main ============================
if __name__ == "__main__":
    app = App()
    app.mainloop()
