from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple, Literal
import numpy as np

@dataclass
class DiagnosticReport:
    n_modes: int
    peak_positions: List[int]
    peak_heights:   List[float]
    top2_separation: int
    secondary_peak_mass: float
    valley_position: Optional[int]
    valley_height: float
    valley_depth_ratio: float
    valley_mass_share: float

    def to_dict(self) -> dict:
        return asdict(self)

def find_strict_local_maxima(p: np.ndarray, min_height: float = 0.0) -> List[int]:
    K = len(p)
    peaks = []
    for i in range(K):
        left = p[i - 1] if i > 0 else -np.inf
        right = p[i + 1] if i < K - 1 else -np.inf
        if p[i] > left and p[i] > right and p[i] >= min_height:
            peaks.append(i)
    return peaks

def diagnose(
    p: np.ndarray,
    min_peak_height: float = 0.0,
    prominence: float = 0.0,
) -> DiagnosticReport:
    p = np.asarray(p, dtype=np.float64)
    K = len(p)

    peaks_0 = find_strict_local_maxima(p, min_height=min_peak_height)

    if prominence > 0.0 and len(peaks_0) >= 2:
        global_max_pos = int(np.argmax(p))
        filtered = []
        for pk in peaks_0:
            if pk == global_max_pos:
                filtered.append(pk)
                continue
            lo, hi = sorted([pk, global_max_pos])
            valley_between = p[lo:hi + 1].min()
            if p[pk] - valley_between >= prominence:
                filtered.append(pk)
        peaks_0 = filtered

    n_modes = len(peaks_0)
    peak_positions = [pk + 1 for pk in peaks_0]
    peak_heights = [float(p[pk]) for pk in peaks_0]

    if n_modes < 2:
        return DiagnosticReport(
            n_modes=n_modes,
            peak_positions=peak_positions,
            peak_heights=peak_heights,
            top2_separation=0,
            secondary_peak_mass=0.0,
            valley_position=None,
            valley_height=float("inf"),
            valley_depth_ratio=0.0,
            valley_mass_share=0.0,
        )

    order = np.argsort(peak_heights)[::-1]
    top1 = peaks_0[order[0]]
    top2 = peaks_0[order[1]]
    top1_height = float(p[top1])
    top2_height = float(p[top2])

    top2_separation = int(abs(top1 - top2))
    secondary_peak_mass = top2_height

    lo, hi = sorted([top1, top2])
    valley_slice = p[lo:hi + 1]
    if hi - lo <= 1:
        valley_position = None
        valley_height = min(top1_height, top2_height)
        valley_depth_ratio = 0.0
        valley_mass_share = 0.0
    else:
        interior = p[lo + 1:hi]
        v_local_idx = int(np.argmin(interior))
        valley_position = (lo + 1 + v_local_idx) + 1
        valley_height = float(interior.min())
        min_peak = min(top1_height, top2_height)
        if min_peak > 0:
            valley_depth_ratio = max(0.0, 1.0 - valley_height / min_peak)
        else:
            valley_depth_ratio = 0.0
        valley_mass_share = float(interior.sum())

    return DiagnosticReport(
        n_modes=n_modes,
        peak_positions=peak_positions,
        peak_heights=peak_heights,
        top2_separation=top2_separation,
        secondary_peak_mass=secondary_peak_mass,
        valley_position=valley_position,
        valley_height=valley_height,
        valley_depth_ratio=valley_depth_ratio,
        valley_mass_share=valley_mass_share,
    )

def valley_mass_ratio_alt(report: DiagnosticReport, p: np.ndarray) -> float:
    if report.n_modes < 2 or report.valley_position is None:
        return 0.0
    p = np.asarray(p)
    top_two = sorted(report.peak_positions[:2])
    pk_mass = sum(p[pp - 1] for pp in top_two[:2])
    if pk_mass <= 0:
        return 0.0
    return report.valley_mass_share / pk_mass

Stratum = Literal["unimodal", "weak_mm", "strong_mm"]

@dataclass
class StrataThresholds:
    depth_thresh: float = 0.5
    sep_thresh: int = 2
    mass_thresh: float = 0.15

    def to_dict(self) -> dict:
        return asdict(self)

def classify_stratum(report: DiagnosticReport, thr: StrataThresholds) -> Stratum:
    if report.n_modes <= 1:
        return "unimodal"
    if (
        report.valley_depth_ratio >= thr.depth_thresh
        and report.top2_separation >= thr.sep_thresh
        and report.secondary_peak_mass >= thr.mass_thresh
    ):
        return "strong_mm"
    return "weak_mm"

def diagnose_and_classify(
    probs: np.ndarray,
    thr: StrataThresholds,
    min_peak_height: float = 0.0,
    prominence: float = 0.0,
) -> Tuple[List[DiagnosticReport], List[Stratum]]:
    reports = []
    strata = []
    for i in range(probs.shape[0]):
        r = diagnose(probs[i], min_peak_height=min_peak_height,
                     prominence=prominence)
        s = classify_stratum(r, thr)
        reports.append(r)
        strata.append(s)
    return reports, strata

def stratum_fractions(strata: List[Stratum]) -> dict:
    n = len(strata)
    if n == 0:
        return {"unimodal": 0.0, "weak_mm": 0.0, "strong_mm": 0.0}
    counts = {"unimodal": 0, "weak_mm": 0, "strong_mm": 0}
    for s in strata:
        counts[s] += 1
    return {k: v / n for k, v in counts.items()}
