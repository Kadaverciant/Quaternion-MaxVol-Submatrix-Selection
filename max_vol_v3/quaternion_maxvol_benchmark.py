"""Robust quaternion Greedy MaxVol for fair CUR benchmarks.

This module is a wrapper of the Greedy MaxVol implementation.

Main design choices
-------------------
* The row and column replacement formulas preserve the quaternion multiplication
  order from the paper.
* The square core is inverted through the standard complex embedding Phi.
* A singular core is never silently replaced by a Moore--Penrose inverse: the
  square Greedy MaxVol theory and Sherman--Morrison updates require a true inverse.
* Rank-one inverse updates are checked periodically.  The inverse is recomputed
  when its residual becomes too large.
* A hard swap limit and cycle guard prevent unbounded inner loops.
* If the initial core is numerically singular, retry once with column pivots
  of A and row pivots from the adjoint of the selected columns.

The module relies on NumPy, numpy-quaternion, and QuatIca.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Literal

import numpy as np
import quaternion

from quatica.utils import (
    quat_frobenius_norm,
    quat_hermitian,
    quat_matmat,
)

InitStrategy = Literal["qr", "norm"]

__all__ = [
    "MaxVolResult",
    "maxvol_greedy",
    "quaternion_inverse_phi",
    "quaternion_qr_pivot",
]


_Q0 = quaternion.quaternion(0.0, 0.0, 0.0, 0.0)
_Q1 = quaternion.quaternion(1.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class MaxVolResult:
    """Output of :func:`maxvol_greedy`."""

    row_indices: np.ndarray
    column_indices: np.ndarray
    core: np.ndarray
    core_inverse: np.ndarray
    info: dict[str, Any]

    def reconstruct_native(self, A: np.ndarray) -> np.ndarray:
        """Return the native cross approximation A[:,J] B^{-1} A[I,:]."""
        C = A[:, self.column_indices]
        R = A[self.row_indices, :]
        return quat_matmat(quat_matmat(C, self.core_inverse), R)


def _validate_quaternion_matrix(A: np.ndarray) -> None:
    if not isinstance(A, np.ndarray) or A.dtype != np.quaternion:
        raise TypeError("A must be a NumPy array with dtype=np.quaternion.")
    if A.ndim != 2:
        raise ValueError(f"A must be two-dimensional; got shape {A.shape}.")
    if min(A.shape) == 0:
        raise ValueError("A must have nonzero dimensions.")


def _quat_to_complex_blocks(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = quaternion.as_float_array(Q)
    A = values[..., 0] + 1j * values[..., 1]
    B = values[..., 2] + 1j * values[..., 3]
    return A, B


def _complex_blocks_to_quat(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    values = np.stack(
        (A.real, A.imag, B.real, B.imag),
        axis=-1,
    )
    return quaternion.as_quat_array(values)


def _phi(Q: np.ndarray) -> np.ndarray:
    """Standard multiplicative complex embedding of a quaternion matrix."""
    A, B = _quat_to_complex_blocks(Q)
    return np.block(
        [
            [A, B],
            [-np.conjugate(B), np.conjugate(A)],
        ]
    )


class _SingularCoreError(np.linalg.LinAlgError):
    """Distinguish a failed singular-value test from a failed factorization."""

    def __init__(self, ratio: float, cutoff: float):
        self.ratio = ratio
        super().__init__(
            f"Numerically singular quaternion core: sigma_min/sigma_max={ratio:.3e}, "
            f"required ratio > {cutoff:.3e}."
        )


def _singular_cutoff(k: int, singular_rtol: float | None) -> float:
    if singular_rtol is None:
        return float(2 * k * np.finfo(float).eps)
    if not np.isfinite(singular_rtol) or singular_rtol < 0:
        raise ValueError("singular_rtol must be finite and nonnegative.")
    return float(singular_rtol)


def quaternion_inverse_phi(
    B: np.ndarray,
    *,
    singular_rtol: float | None = None,
) -> tuple[np.ndarray, float]:
    """Compute a true two-sided quaternion inverse through the Phi embedding.

    Returns
    -------
    inverse
        Quaternion inverse of ``B``.
    condition
        2-norm condition number of ``Phi(B)``.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the square core is singular to working precision.

    Notes
    -----
    The routine deliberately does not fall back to a pseudoinverse.  Such a
    fallback would invalidate the inverse-based MaxVol coefficient test and the
    Sherman--Morrison updates.
    """
    _validate_quaternion_matrix(B)
    if B.shape[0] != B.shape[1]:
        raise ValueError("quaternion_inverse_phi requires a square matrix.")

    cutoff = _singular_cutoff(B.shape[0], singular_rtol)
    PhiB = _phi(B)
    if not np.isfinite(PhiB).all():
        raise _SingularCoreError(np.nan, cutoff)
    singular_values = np.linalg.svd(PhiB, compute_uv=False)
    if not np.isfinite(singular_values).all():
        raise _SingularCoreError(np.nan, cutoff)
    if singular_values[0] == 0.0:
        raise _SingularCoreError(0.0, cutoff)

    relative_smallest = float(singular_values[-1] / singular_values[0])
    if not np.isfinite(relative_smallest) or relative_smallest <= cutoff:
        raise _SingularCoreError(relative_smallest, cutoff)

    PhiB_inv = np.linalg.inv(PhiB)
    k = B.shape[0]
    A_inv = PhiB_inv[:k, :k]
    B_inv = PhiB_inv[:k, k : 2 * k]
    inverse = _complex_blocks_to_quat(A_inv, B_inv)
    condition = float(singular_values[0] / singular_values[-1])
    return inverse, condition


def _identity_quaternion(n: int) -> np.ndarray:
    I = np.zeros((n, n), dtype=np.quaternion)
    for j in range(n):
        I[j, j] = _Q1
    return I


def _inverse_residual(B: np.ndarray, B_inv: np.ndarray) -> float:
    """Relative two-sided inverse residual."""
    k = B.shape[0]
    I = _identity_quaternion(k)
    left = float(quat_frobenius_norm(quat_matmat(B, B_inv) - I))
    right = float(quat_frobenius_norm(quat_matmat(B_inv, B) - I))
    return max(left, right) / max(1.0, np.sqrt(float(k)))


def _column_norm2_from(A: np.ndarray, column: int, row_start: int) -> float:
    norm_value = float(
        quat_frobenius_norm(A[row_start:, column : column + 1])
    )
    return norm_value * norm_value


def _householder_vector(x: np.ndarray) -> tuple[np.ndarray, float]:
    sigma = float(np.sum(np.abs(x) ** 2))
    if sigma == 0.0:
        return x.copy(), 0.0

    x0 = x[0]
    x0_abs = float(abs(x0))
    norm_x = float(np.sqrt(sigma))
    phase = x0 / x0_abs if x0_abs > 0.0 else _Q1
    alpha = -phase * norm_x

    v = x.copy()
    v[0] = v[0] - alpha
    vv = float(np.sum(np.abs(v) ** 2))
    beta = 0.0 if vv == 0.0 else 2.0 / vv
    return v, beta


def _apply_reflector_left(
    A: np.ndarray,
    v: np.ndarray,
    beta: float,
) -> np.ndarray:
    if beta == 0.0:
        return A

    v_h_A = (np.conjugate(v)[:, None] * A).sum(axis=0)
    return A - (beta * v[:, None]) * v_h_A[None, :]


def _build_thin_q(
    rows: int,
    columns: int,
    reflectors: list[np.ndarray],
    betas: list[float],
    starts: list[int],
) -> np.ndarray:
    Q = np.zeros((rows, columns), dtype=np.quaternion)
    for j in range(columns):
        Q[j, j] = _Q1

    for idx in range(len(starts) - 1, -1, -1):
        start = starts[idx]
        Q[start:, :] = _apply_reflector_left(
            Q[start:, :],
            reflectors[idx],
            betas[idx],
        )
    return Q


def quaternion_qr_pivot(
    A: np.ndarray,
    *,
    rank: int | None = None,
    compute_q: bool = False,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """Quaternion Householder QR with column pivoting.

    The returned permutation ``pivots`` satisfies
    ``A[:, pivots] = Q @ R`` when ``compute_q=True``.
    """
    _validate_quaternion_matrix(A)
    work = A.copy()
    m, n = work.shape
    full_steps = min(m, n)
    requested_steps = full_steps if rank is None else min(int(rank), full_steps)
    if requested_steps < 0:
        raise ValueError("rank must be nonnegative.")

    # A complete Q,R pair requires all Householder steps.  The abbreviated
    # factorization is used only when the caller asks for pivots.
    steps = full_steps if compute_q else requested_steps

    pivots = np.arange(n, dtype=int)
    norms = np.array(
        [_column_norm2_from(work, j, 0) for j in range(n)],
        dtype=float,
    )
    original_norms = norms.copy()

    reflectors: list[np.ndarray] = []
    betas: list[float] = []
    starts: list[int] = []

    for k in range(steps):
        pivot = k + int(np.argmax(norms[k:]))
        if pivot != k:
            work[:, [k, pivot]] = work[:, [pivot, k]]
            norms[[k, pivot]] = norms[[pivot, k]]
            original_norms[[k, pivot]] = original_norms[[pivot, k]]
            pivots[[k, pivot]] = pivots[[pivot, k]]

        v, beta = _householder_vector(work[k:, k])
        work[k:, k:] = _apply_reflector_left(
            work[k:, k:],
            v,
            beta,
        )
        if k + 1 < m:
            work[k + 1 :, k] = _Q0

        reflectors.append(v)
        betas.append(beta)
        starts.append(k)

        for j in range(k + 1, n):
            norms[j] = max(
                0.0,
                norms[j] - float(abs(work[k, j]) ** 2),
            )

        for j in range(k + 1, n):
            if norms[j] <= 1.0e-3 * original_norms[j]:
                norms[j] = _column_norm2_from(work, j, k + 1)
                original_norms[j] = norms[j]

    q_columns = min(m, n)
    if m >= n:
        R = work[:n, :n].copy()
        Q = (
            _build_thin_q(m, n, reflectors, betas, starts)
            if compute_q
            else None
        )
    else:
        R = work[:m, :].copy()
        Q = (
            _build_thin_q(m, m, reflectors, betas, starts)
            if compute_q
            else None
        )

    return Q, R, pivots


def _qr_indices(A: np.ndarray, k: int) -> list[int]:
    _, _, pivots = quaternion_qr_pivot(A, rank=k, compute_q=False)
    if len(pivots) < k:
        raise np.linalg.LinAlgError(f"Quaternion QR returned fewer than k={k} pivots")
    return pivots[:k].astype(int).tolist()


def _initialize_indices(
    A: np.ndarray,
    k: int,
    strategy: InitStrategy,
) -> tuple[list[int], list[int]]:
    m, n = A.shape

    if strategy == "norm":
        values = quaternion.as_float_array(A)
        column_energy = np.sum(values * values, axis=(0, 2))
        J = np.argsort(-column_energy)[:k].astype(int).tolist()

        restricted = values[:, J, :]
        row_energy = np.sum(restricted * restricted, axis=(1, 2))
        I = np.argsort(-row_energy)[:k].astype(int).tolist()
        return I, J

    if strategy != "qr":
        raise ValueError("init_strategy must be 'qr' or 'norm'.")

    J = _qr_indices(A, k)
    I = _qr_indices(quat_hermitian(A), k)
    return I, J


def _best_candidate(
    coefficients: np.ndarray,
    forbidden: list[int],
    *,
    rows: bool,
) -> tuple[int, int, float]:
    absolute = np.abs(coefficients)
    mask = np.ones_like(absolute, dtype=bool)
    if rows:
        mask[np.asarray(forbidden, dtype=int), :] = False
    else:
        mask[:, np.asarray(forbidden, dtype=int)] = False

    if not np.any(mask):
        return 0, 0, 0.0

    flat = int(np.argmax(np.where(mask, absolute, -np.inf)))
    first, second = divmod(flat, absolute.shape[1])
    return first, second, float(absolute[first, second])


def _row_inverse_update(
    B_inv: np.ndarray,
    position: int,
    new_row: np.ndarray,
    old_row: np.ndarray,
    *,
    denominator_tol: float,
) -> np.ndarray | None:
    k = B_inv.shape[0]
    e = np.zeros((k, 1), dtype=np.quaternion)
    e[position, 0] = _Q1

    delta = (new_row - old_row).reshape(1, k)
    c = quat_matmat(B_inv, e)
    denominator = _Q1 + quat_matmat(delta, c)[0, 0]
    if not np.isfinite(abs(denominator)) or abs(denominator) <= denominator_tol:
        return None

    correction = quat_matmat(
        c * denominator.inverse(),
        quat_matmat(delta, B_inv),
    )
    return B_inv - correction


def _column_inverse_update(
    B_inv: np.ndarray,
    position: int,
    new_column: np.ndarray,
    old_column: np.ndarray,
    *,
    denominator_tol: float,
) -> np.ndarray | None:
    k = B_inv.shape[0]
    e_h = np.zeros((1, k), dtype=np.quaternion)
    e_h[0, position] = _Q1

    delta = (new_column - old_column).reshape(k, 1)
    c = quat_matmat(B_inv, delta)
    denominator = _Q1 + quat_matmat(e_h, c)[0, 0]
    if not np.isfinite(abs(denominator)) or abs(denominator) <= denominator_tol:
        return None

    correction = quat_matmat(
        c * denominator.inverse(),
        quat_matmat(e_h, B_inv),
    )
    return B_inv - correction


def maxvol_greedy(
    A: np.ndarray,
    k: int,
    *,
    tol: float = 1.0e-2,
    max_sweeps: int = 50,
    max_total_swaps: int | None = None,
    init_strategy: InitStrategy = "qr",
    use_rank1_updates: bool = True,
    denominator_tol: float = 1.0e-12,
    inverse_residual_tol: float = 1.0e-8,
    check_inverse_every: int = 10,
    singular_rtol: float | None = None,
    track_history: bool = False,
    verbose: bool = False,
) -> MaxVolResult:
    """Select a large-volume ``k x k`` quaternion submatrix.

    The method follows the alternating row/column Greedy MaxVol algorithm from
    the quaternion MaxVol paper.

    Parameters
    ----------
    A
        Quaternion matrix of shape ``(m,n)``.
    k
        Number of selected rows and columns.
    tol
        Stop a phase when all admissible coefficients are at most ``1+tol``.
    max_sweeps
        Maximum number of alternating row/column sweeps.
    max_total_swaps
        Hard cap on accepted swaps.  The default is ``10*(m+n)``.
    init_strategy
        ``"qr"`` or ``"norm"``. If the initial core fails the singularity test,
        retry with pivoted QR of A followed by pivoted QR of A[:, J]^H.
        A second failure raises LinAlgError at the requested k.
    use_rank1_updates
        Use quaternion Sherman--Morrison updates.  If false, recompute the core
        inverse after every swap.
    inverse_residual_tol
        Recompute the inverse when the normalized two-sided residual exceeds
        this value.
    check_inverse_every
        Number of accepted swaps between inverse-residual checks.
    singular_rtol
        Relative singularity threshold applied to ``Phi(B)``, default 2*k*eps.
    track_history
        Store index sets and diagnostics after accepted swaps.
    """
    _validate_quaternion_matrix(A)
    m, n = A.shape
    if not isinstance(k, (int, np.integer)) or not (1 <= int(k) <= min(m, n)):
        raise ValueError(f"k must satisfy 1 <= k <= {min(m,n)}.")
    k = int(k)

    if tol < 0.0:
        raise ValueError("tol must be nonnegative.")
    if max_sweeps < 1:
        raise ValueError("max_sweeps must be positive.")
    if check_inverse_every < 1:
        raise ValueError("check_inverse_every must be positive.")
    if max_total_swaps is None:
        max_total_swaps = 10 * (m + n)
    if max_total_swaps < 1:
        raise ValueError("max_total_swaps must be positive.")

    start_time = time.perf_counter()
    cutoff = _singular_cutoff(k, singular_rtol)
    I, J = _initialize_indices(A, k, init_strategy)
    B = A[np.ix_(I, J)].copy()
    try:
        B_inv, condition = quaternion_inverse_phi(B, singular_rtol=cutoff)
    except _SingularCoreError as first:
        # The independent QR already found the column pivots of A.
        if init_strategy != "qr":
            J = _qr_indices(A, k)
        C = A[:, J]
        I = _qr_indices(quat_hermitian(C), k)
        B = C[I, :]
        try:
            B_inv, condition = quaternion_inverse_phi(B, singular_rtol=cutoff)
        except _SingularCoreError as retry:
            raise np.linalg.LinAlgError(
                f"Numerically singular initial core at k={k} after sequential QR "
                f"(first ratio={first.ratio:.3e}, retry ratio={retry.ratio:.3e}, "
                f"required ratio > {cutoff:.3e})"
            ) from retry
        first_ratio = first.ratio
        reselected = True
    else:
        first_ratio = 1.0 / condition
        reselected = False
    initialization = {
        "first_ratio": first_ratio,
        "accepted_ratio": 1.0 / condition,
        "cutoff": cutoff,
        "reselected": reselected,
    }

    row_swaps = 0
    column_swaps = 0
    sweeps = 0
    inverse_recomputations = 1
    inverse_update_failures = 0
    swaps_since_check = 0
    status = "converged"
    history: list[dict[str, Any]] | None = [] if track_history else None
    visited: set[tuple[tuple[int, ...], tuple[int, ...]]] = {
        (tuple(I), tuple(J))
    }

    def recompute_inverse() -> tuple[np.ndarray, float]:
        nonlocal inverse_recomputations
        inverse_recomputations += 1
        return quaternion_inverse_phi(
            B,
            singular_rtol=singular_rtol,
        )

    def after_swap(updated: np.ndarray | None) -> tuple[np.ndarray, float]:
        nonlocal inverse_update_failures, swaps_since_check

        if not use_rank1_updates:
            swaps_since_check = 0
            return recompute_inverse()

        if updated is None:
            inverse_update_failures += 1
            swaps_since_check = 0
            return recompute_inverse()

        swaps_since_check += 1
        current_condition = float("nan")
        if swaps_since_check >= check_inverse_every:
            residual = _inverse_residual(B, updated)
            swaps_since_check = 0
            if not np.isfinite(residual) or residual > inverse_residual_tol:
                return recompute_inverse()
        return updated, current_condition

    def register_state() -> None:
        state = (tuple(I), tuple(J))
        if state in visited:
            raise RuntimeError(
                "Greedy MaxVol revisited a previous core. "
                "This indicates a singular or numerically unstable inverse."
            )
        visited.add(state)

    def record(phase: str, coefficient: float) -> None:
        if history is not None:
            history.append(
                {
                    "phase": phase,
                    "coefficient": coefficient,
                    "rows": I.copy(),
                    "columns": J.copy(),
                    "inverse_residual": _inverse_residual(B, B_inv),
                }
            )

    try:
        for sweep in range(max_sweeps):
            changed = False

            while True:
                C_hat = quat_matmat(A[:, J], B_inv)
                p, q, coefficient = _best_candidate(
                    C_hat,
                    I,
                    rows=True,
                )
                if coefficient <= 1.0 + tol:
                    break
                if row_swaps + column_swaps >= max_total_swaps:
                    status = "max_total_swaps"
                    break

                old_row = B[q, :].copy()
                new_row = A[p, J].copy()
                I[q] = int(p)
                B[q, :] = new_row

                updated = (
                    _row_inverse_update(
                        B_inv,
                        q,
                        new_row,
                        old_row,
                        denominator_tol=denominator_tol,
                    )
                    if use_rank1_updates
                    else None
                )
                B_inv, new_condition = after_swap(updated)
                if np.isfinite(new_condition):
                    condition = new_condition

                row_swaps += 1
                changed = True
                register_state()
                record("row", coefficient)

            if status == "max_total_swaps":
                break

            while True:
                R_hat = quat_matmat(B_inv, A[I, :])
                q, r, coefficient = _best_candidate(
                    R_hat,
                    J,
                    rows=False,
                )
                if coefficient <= 1.0 + tol:
                    break
                if row_swaps + column_swaps >= max_total_swaps:
                    status = "max_total_swaps"
                    break

                old_column = B[:, q].copy()
                new_column = A[I, r].copy()
                J[q] = int(r)
                B[:, q] = new_column

                updated = (
                    _column_inverse_update(
                        B_inv,
                        q,
                        new_column,
                        old_column,
                        denominator_tol=denominator_tol,
                    )
                    if use_rank1_updates
                    else None
                )
                B_inv, new_condition = after_swap(updated)
                if np.isfinite(new_condition):
                    condition = new_condition

                column_swaps += 1
                changed = True
                register_state()
                record("column", coefficient)

            sweeps = sweep + 1
            if status == "max_total_swaps" or not changed:
                break
        else:
            status = "max_sweeps"

    except np.linalg.LinAlgError as error:
        raise np.linalg.LinAlgError(
            "Greedy MaxVol encountered a singular core during the selection. "
            "Reduce k or use data with numerical rank at least k."
        ) from error

    # Final exact recomputation and diagnostics.
    B = A[np.ix_(I, J)].copy()
    B_inv, condition = quaternion_inverse_phi(
        B,
        singular_rtol=singular_rtol,
    )
    inverse_recomputations += 1
    final_inverse_residual = _inverse_residual(B, B_inv)

    C_hat = quat_matmat(A[:, J], B_inv)
    R_hat = quat_matmat(B_inv, A[I, :])
    row_mask = np.ones(C_hat.shape, dtype=bool)
    row_mask[np.asarray(I, dtype=int), :] = False
    column_mask = np.ones(R_hat.shape, dtype=bool)
    column_mask[:, np.asarray(J, dtype=int)] = False
    max_row_coefficient = (
        float(np.max(np.abs(C_hat[row_mask]))) if np.any(row_mask) else 0.0
    )
    max_column_coefficient = (
        float(np.max(np.abs(R_hat[column_mask]))) if np.any(column_mask) else 0.0
    )

    info = {
        "initialization": initialization,
        "status": status,
        "row_swaps": row_swaps,
        "column_swaps": column_swaps,
        "iterations": row_swaps + column_swaps,
        "sweeps": sweeps,
        "inverse_recomputations": inverse_recomputations,
        "inverse_update_failures": inverse_update_failures,
        "inverse_residual": final_inverse_residual,
        "core_condition_phi": condition,
        "max_row_coefficient": max_row_coefficient,
        "max_column_coefficient": max_column_coefficient,
        "elapsed_time": time.perf_counter() - start_time,
        "history": history,
    }

    if verbose:
        print(
            "MaxVol:",
            f"status={status},",
            f"swaps={info['iterations']},",
            f"sweeps={sweeps},",
            f"inverse residual={final_inverse_residual:.3e},",
            f"cond(Phi(B))={condition:.3e}",
        )

    return MaxVolResult(
        row_indices=np.asarray(I, dtype=int),
        column_indices=np.asarray(J, dtype=int),
        core=B,
        core_inverse=B_inv,
        info=info,
    )
