"""Deterministic throughput / convergence study on a synthetic symmetric game."""

import time

import numpy as np

from .possession import Team, simulate

for n in (1000, 10000, 100000):
    started = time.perf_counter()
    p = np.array(
        [
            (h > a).mean()
            for h, a in (simulate(Team(), Team(), n=n, seed=k) for k in range(8))
        ]
    )
    print(
        n,
        "ms/game",
        round((time.perf_counter() - started) * 125, 2),
        "RMSE",
        np.sqrt(np.mean((p - 0.5) ** 2)),
        "ideal SE",
        0.5 / np.sqrt(n),
    )
