from __future__ import annotations

from typing import List, Tuple

import numpy as np

def components(C: List[int]) -> List[Tuple[int, int]]:
    if not C:
        return []
    s = sorted(C)
    comps = []
    run_start = prev = s[0]
    for y in s[1:]:
        if y == prev + 1:
            prev = y
        else:
            comps.append((run_start, prev))
            run_start = prev = y
    comps.append((run_start, prev))
    return comps

def project_to_budget(C: List[int], M_out: int) -> List[int]:
    if M_out < 1:
        raise ValueError("M_out must be >= 1")
    comps = components(C)
    while len(comps) > M_out:
        gi = min(range(len(comps) - 1),
                 key=lambda i: (comps[i + 1][0] - comps[i][1] - 1, i))
        comps[gi] = (comps[gi][0], comps[gi + 1][1])
        del comps[gi + 1]
    out: List[int] = []
    for s, e in comps:
        out.extend(range(s, e + 1))
    return out

def brute_min_superset(C: List[int], M_out: int, K: int) -> int:
    Cset = set(C)
    rest = [y for y in range(1, K + 1) if y not in Cset]
    best = None
    n = len(rest)
    for mask in range(1 << n):
        add = [rest[i] for i in range(n) if (mask >> i) & 1]
        S = sorted(Cset.union(add))
        if len(components(S)) <= M_out:
            if best is None or len(S) < best:
                best = len(S)
    return best if best is not None else len(C)

if __name__ == "__main__":
    C = [2, 3, 6, 9, 10]
    print("C =", C, "components:", components(C))
    for Mp in (3, 2, 1):
        print(f"  project to M'={Mp}: {project_to_budget(C, Mp)}")
