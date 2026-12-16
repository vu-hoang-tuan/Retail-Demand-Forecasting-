"""
Precomputed Gradient Descent Stepsize Schedules.

Implements exact deterministic schedules from:
1. Constant Stepsize Folklore:
   - Smooth convex & proximal GD: alpha_t = 1 / M
   - Strongly convex vanilla GD:  alpha_t = 2 / (M + m)
2. Chebyshev Stepsize Schedule (Young 1953) with Lebedev-Finogenov (1971)
   recursive stability permutation for m-strongly convex, M-smooth quadratics.
3. Strongly-Convex Silver Stepsize Schedule (Altschuler & Parrilo 2023a, Part I,
   arXiv:2309.07879): O(kappa^{log_rho 2} log(1/eps)) without momentum.
4. Smooth-Convex & Proximal Silver Stepsize Schedule (Altschuler & Parrilo 2023b,
   Part II, arXiv:2309.16530; Bok & Altschuler 2025, COLT, arXiv:2412.05497):
   alpha_t = (1 + rho^{nu(t+1) - 1}) / M, achieving O(n^{-log_2 rho}) ~ O(n^{-1.2716}).
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np


SILVER_RATIO: float = 1.0 + math.sqrt(2.0)  # rho = 1 + sqrt(2) ~ 2.41421356


@dataclass
class StepsizeSchedule:
    """Precomputed sequence of gradient descent step sizes {alpha_t}_{t=0}^{T-1}."""
    name: str
    stepsizes: np.ndarray
    checkpoints: list[int]          # Iteration counts (1-indexed) where multi-step bounds hold
    M: float
    m: float = 0.0
    theoretical_bound: dict[int, float] | None = None  # Checkpoint -> guaranteed contraction/rate


def two_adic_valuation(i: int) -> int:
    """
    Return nu(i): the largest integer j >= 0 such that 2^j divides i (for i >= 1).
    Examples: nu(1)=0, nu(2)=1, nu(3)=0, nu(4)=2, nu(8)=3.
    """
    if i <= 0:
        raise ValueError(f"two_adic_valuation requires positive integer i >= 1, got {i}")
    return (i & -i).bit_length() - 1


def constant_schedule(
    horizon: int,
    M: float,
    m: float = 0.0,
    optimal_strongly_convex: bool = False,
) -> StepsizeSchedule:
    """
    Standard constant stepsize schedule:
    - alpha = 2 / (M + m) if optimal_strongly_convex and m > 0 (vanilla GD)
    - alpha = 1 / M otherwise (standard smooth convex & proximal GD)
    """
    if optimal_strongly_convex and m > 0.0:
        alpha = 2.0 / (M + m)
        name = "Constant GD (2/(M+m))"
    else:
        alpha = 1.0 / M
        name = "Constant (1/M)"

    steps = np.full(horizon, alpha, dtype=np.float64)
    checkpoints = list(range(1, horizon + 1))
    return StepsizeSchedule(name=name, stepsizes=steps, checkpoints=checkpoints, M=M, m=m)


def silver_convex_schedule(
    horizon: int,
    M: float,
    proximal_bound: bool = False,
) -> StepsizeSchedule:
    """
    Smooth (non-strongly) convex & proximal Silver Stepsize Schedule
    (Altschuler & Parrilo 2023b, Def. 2.1; Bok & Altschuler 2025, Theorem 1).

    Normalized t-th stepsize (0-indexed):
        tilde_alpha_t = 1 + rho^{nu(t + 1) - 1}
    Scaled stepsize:
        alpha_t = tilde_alpha_t / M

    Guaranteed acceleration checkpoints occur at horizons n = 2^k - 1.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    steps = np.empty(horizon, dtype=np.float64)
    for t in range(horizon):
        nu = two_adic_valuation(t + 1)
        steps[t] = (1.0 + (SILVER_RATIO ** (nu - 1))) / M

    checkpoints: list[int] = []
    bounds: dict[int, float] = {}
    k = 1
    while (1 << k) - 1 <= horizon:
        n_chk = (1 << k) - 1
        checkpoints.append(n_chk)
        if proximal_bound:
            # Bok & Altschuler (2025, Proof of Theorem 1): F(x_n) - F* <= [rho / (sqrt(2)*(4*rho^k - 2))] M ||x0-x*||^2
            bounds[n_chk] = SILVER_RATIO / (math.sqrt(2.0) * (4.0 * (SILVER_RATIO ** k) - 2.0))
        else:
            # Altschuler & Parrilo (2023b, Eq. 1.4): r_k = 1 / (1 + sqrt(4*rho^{2k} - 3))
            bounds[n_chk] = 1.0 / (1.0 + math.sqrt(4.0 * (SILVER_RATIO ** (2 * k)) - 3.0))
        k += 1

    if checkpoints and checkpoints[-1] != horizon:
        checkpoints.append(horizon)

    label = "Silver Proximal (COLT'25)" if proximal_bound else "Silver Convex (Part II)"
    return StepsizeSchedule(
        name=label,
        stepsizes=steps,
        checkpoints=checkpoints,
        M=M,
        m=0.0,
        theoretical_bound=bounds,
    )


def _silver_strongly_convex_dyadic_sequences(
    max_k: int,
    M: float,
    m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Silver sequences (a_{2^j}, b_{2^j}, tau_{2^j}) for j = 0, 1, ..., max_k
    from Altschuler & Parrilo (2023a, Section 3.1-3.4), using a cancellation-free
    recurrence on xi_j = 1 - z_{2^j} so float64 remains accurate for arbitrarily large k.
    """
    if not (0.0 < m <= M):
        raise ValueError(f"Require 0 < m <= M, got m={m}, M={M}")

    kappa = M / m
    a_seq = np.empty(max_k + 1, dtype=np.float64)
    b_seq = np.empty(max_k + 1, dtype=np.float64)
    tau_seq = np.empty(max_k + 1, dtype=np.float64)

    # Base case j = 0 (n = 2^0 = 1): y_1 = z_1 = 1 / kappa, xi_0 = 1 - 1 / kappa
    z_curr = 1.0 / kappa
    xi_curr = (kappa - 1.0) / kappa
    y_curr = z_curr

    a_seq[0] = (1.0 + kappa * y_curr) / (M * (1.0 + y_curr))
    b_seq[0] = (1.0 + kappa * z_curr) / (M * (1.0 + z_curr))
    tau_seq[0] = (xi_curr / (2.0 - xi_curr)) ** 2

    for j in range(1, max_k + 1):
        hypot = math.sqrt(1.0 + xi_curr * xi_curr)
        growth = xi_curr + hypot
        y_next = z_curr / growth
        # Cancellation-free formula for xi_next = 1 - z_curr * (xi_curr + sqrt(1 + xi_curr^2))
        xi_next = (xi_curr * xi_curr * (hypot + xi_curr)) / (hypot + 1.0)
        z_next = 1.0 - xi_next

        a_seq[j] = (1.0 + kappa * y_next) / (M * (1.0 + y_next))
        b_seq[j] = (1.0 + kappa * z_next) / (M * (1.0 + z_next))
        tau_seq[j] = (xi_next / (2.0 - xi_next)) ** 2

        z_curr = z_next
        xi_curr = xi_next

    return a_seq, b_seq, tau_seq


def silver_strongly_convex_schedule(
    horizon: int,
    M: float,
    m: float,
) -> StepsizeSchedule:
    """
    Strongly-Convex Silver Stepsize Schedule (Altschuler & Parrilo 2023a, Section 3)
    for dyadic horizon n = 2^k:
      - step t in {0, ..., 2^k - 2}: a_{2^{nu(t+1) + 1}}
      - final step t = 2^k - 1:      b_{2^k}
    """
    if horizon < 1 or (horizon & (horizon - 1)) != 0:
        raise ValueError(f"silver_strongly_convex_schedule requires power-of-2 horizon 2^k, got {horizon}")
    if m <= 0.0:
        raise ValueError("silver_strongly_convex_schedule requires m > 0")

    k = horizon.bit_length() - 1
    a_seq, b_seq, tau_seq = _silver_strongly_convex_dyadic_sequences(k, M=M, m=m)

    if k == 0:
        steps = np.array([b_seq[0]], dtype=np.float64)
        checkpoints = [1]
    else:
        steps = np.empty(horizon, dtype=np.float64)
        for t in range(horizon - 1):
            steps[t] = a_seq[two_adic_valuation(t + 1) + 1]
        steps[horizon - 1] = b_seq[k]
        checkpoints = [1 << sub_k for sub_k in range(1, k + 1)]

    return StepsizeSchedule(
        name="Silver Strongly-Convex (Part I)",
        stepsizes=steps,
        checkpoints=checkpoints,
        M=M,
        m=m,
        theoretical_bound={horizon: float(tau_seq[k])},
    )


def _lebedev_finogenov_permutation(n: int) -> np.ndarray:
    """
    Construct a numerically stable permutation of {0, 1, ..., n-1} for Chebyshev
    roots using Lebedev-Finogenov (1971) recursive pairing.
    """
    if n <= 1:
        return np.zeros(n, dtype=np.int32)

    p2 = 1 << (n - 1).bit_length()
    perm = [0]
    size = 1
    while size < p2:
        next_perm = []
        for idx in perm:
            next_perm.append(idx)
            next_perm.append(2 * size - 1 - idx)
        perm = next_perm
        size *= 2

    return np.array([x for x in perm if x < n], dtype=np.int32)


def chebyshev_schedule(
    horizon: int,
    M: float,
    m: float,
    cycle_len: int | None = None,
) -> StepsizeSchedule:
    """
    Young's (1953) Chebyshev Stepsize Schedule for m-strongly convex, M-smooth
    quadratic optimization, stabilized with Lebedev-Finogenov fractal ordering.

    Note: Provably optimal O(sqrt(kappa) log(1/eps)) on unconstrained quadratics,
    but provably NON-CONTRACTIVE / DIVERGENT on general smooth convex objectives
    (e.g. Huber loss) and proximal objectives (Altschuler & Parrilo 2023a, Footnote 5).
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if m <= 0.0:
        raise ValueError("chebyshev_schedule requires m > 0")

    def build_block(deg: int) -> np.ndarray:
        j = np.arange(deg, dtype=np.float64)
        roots = 0.5 * (M + m) + 0.5 * (M - m) * np.cos((2.0 * j + 1.0) * np.pi / (2.0 * deg))
        perm = _lebedev_finogenov_permutation(deg)
        return 1.0 / roots[perm]

    if cycle_len is not None and cycle_len > 0:
        blk = build_block(cycle_len)
        n_full = horizon // cycle_len
        rem = horizon % cycle_len
        blocks = [blk] * n_full
        checkpoints = [c * cycle_len for c in range(1, n_full + 1)]
        if rem > 0:
            blocks.append(build_block(rem))
            checkpoints.append(horizon)
        steps = np.concatenate(blocks)
    else:
        steps = build_block(horizon)
        checkpoints = [horizon]

    return StepsizeSchedule(
        name="Chebyshev (Young 1953)",
        stepsizes=steps,
        checkpoints=checkpoints,
        M=M,
        m=m,
    )
