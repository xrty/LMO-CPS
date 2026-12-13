from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

NEG = float("-inf")
EPS = 1e-12

@dataclass
class DPResult:
    P_star: np.ndarray
    regions: List[List[int]]
    mass: np.ndarray
    length: np.ndarray
    M: int
    gamma: float
    anchor: Optional[int]

def _better(v_new: float, v_old: float) -> bool:
    return v_new > v_old + EPS

def solve_dp(p: np.ndarray, M: int, gamma: float = 0.0,
             anchor: Optional[int] = None) -> DPResult:
    p = np.asarray(p, dtype=np.float64)
    K = len(p)
    if M < 1:
        raise ValueError("M must be >= 1")
    anchor_k = anchor if anchor is not None else -1
    need_anchor = anchor is not None

    shape = (K + 1, M + 1, K + 1, 2, 2)
    V = np.full(shape, NEG, dtype=np.float64)
    Par = np.empty(shape, dtype=object)

    V[0][0][0][0][0] = 0.0

    for k in range(1, K + 1):
        g = p[k - 1] - gamma
        is_anchor = (k == anchor_k)
        for m in range(0, M + 1):
            for l in range(0, K + 1):
                for ap in (0, 1):
                    if l >= 1:
                        child_a = 1 if is_anchor else ap
                        cands = [(V[k - 1][m][l - 1][1][ap], (k - 1, m, l - 1, 1, ap))]
                        if m >= 1:
                            cands.append(
                                (V[k - 1][m - 1][l - 1][0][ap], (k - 1, m - 1, l - 1, 0, ap)))
                        best_v, best_par = cands[0]
                        for cv, cp in cands[1:]:
                            if _better(cv, best_v):
                                best_v, best_par = cv, cp
                        if best_v > NEG:
                            val = g + best_v
                            if _better(val, V[k][m][l][1][child_a]):
                                V[k][m][l][1][child_a] = val
                                Par[k][m][l][1][child_a] = best_par

                    child_a = ap
                    cands = [
                        (V[k - 1][m][l][0][ap], (k - 1, m, l, 0, ap)),
                        (V[k - 1][m][l][1][ap], (k - 1, m, l, 1, ap)),
                    ]
                    best_v, best_par = cands[0]
                    for cv, cp in cands[1:]:
                        if _better(cv, best_v):
                            best_v, best_par = cv, cp
                    if best_v > NEG and _better(best_v, V[k][m][l][0][child_a]):
                        V[k][m][l][0][child_a] = best_v
                        Par[k][m][l][0][child_a] = best_par

    a_values = (1,) if need_anchor else (0, 1)
    E = np.full(K + 1, NEG, dtype=np.float64)
    term = [None] * (K + 1)
    for l in range(0, K + 1):
        for m in range(0, M + 1):
            for s in (0, 1):
                for a in a_values:
                    v = V[K][m][l][s][a]
                    if _better(v, E[l]):
                        E[l] = v
                        term[l] = (K, m, l, s, a)

    def recover(state) -> List[int]:
        labels = []
        while state is not None and state[0] > 0:
            k, m, l, s, a = state
            if s == 1:
                labels.append(k)
            state = Par[k][m][l][s][a]
        return sorted(labels)

    R_exact = [recover(term[l]) if term[l] is not None else None
               for l in range(0, K + 1)]

    P_star = np.full(K + 1, NEG, dtype=np.float64)
    regions: List[List[int]] = [[] for _ in range(K + 1)]
    best_v = NEG
    best_region: List[int] = []
    for l in range(0, K + 1):
        if E[l] > NEG and _better(E[l], best_v):
            best_v = E[l]
            best_region = R_exact[l] if R_exact[l] is not None else []
        P_star[l] = best_v
        regions[l] = list(best_region)

    mass = np.array([float(p[[y - 1 for y in reg]].sum()) if reg else 0.0
                     for reg in regions])
    length = np.array([len(reg) for reg in regions], dtype=int)

    return DPResult(P_star=P_star, regions=regions, mass=mass, length=length,
                    M=M, gamma=gamma, anchor=anchor)

def region_at_budget(res: DPResult, tau: float) -> List[int]:
    K = len(res.P_star) - 1
    for l in range(0, K + 1):
        if res.mass[l] >= tau - EPS:
            return res.regions[l]
    return res.regions[K]

if __name__ == "__main__":
    p = np.array([0.05, 0.30, 0.02, 0.28, 0.05, 0.30])
    r = solve_dp(p, M=2)
    print("P_star:", np.round(r.P_star, 3))
    for l in range(len(r.regions)):
        print(f"  l={l}: region={r.regions[l]} mass={r.mass[l]:.3f}")
    print("region at tau=0.8:", region_at_budget(r, 0.8))
