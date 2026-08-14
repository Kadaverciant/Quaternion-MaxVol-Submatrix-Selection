"""Reference implementations of two quaternion CUR competitors for QuatIca.

Implemented methods
-------------------
1. QMCUR with uniform or length-based sampling
   P. Wu, K. I. Kou, H. Cai, and Z. Yu,
   "Efficient quaternion CUR method for low-rank approximation to quaternion matrix",
   Numerical Algorithms 99 (2025), 1531--1549.
   DOI: 10.1007/s11075-024-01923-8.

2. Randomized QCUR based on real projectors
   A. Wei and G. Wu,
   "A Randomized CUR Decomposition Based on Real Projectors for Large-scale
   Quaternion Matrices",
   Journal of Scientific Computing 108 (2026), Article 12.
   DOI: 10.1007/s10915-026-03309-5.

The code uses QuatIca's quaternion matrix products, Hermitian transpose, Frobenius
norm, and Q-SVD.  Real-valued SVD/QR operations are used where the second paper
explicitly works with real projectors.

Reproducibility notes
---------------------
* The QMCUR paper writes the sampled indices as subsets.  The default is therefore
  sampling without replacement.  ``replace=True`` is exposed because the paper does
  not state the convention explicitly.
* The real-projector paper specifies RSVD but does not give all tuning parameters in
  its algorithm statement.  ``oversample`` and ``n_iter`` are therefore explicit and
  seeded.  Their defaults match the standard randomized-SVD settings used in QuatIca.
* No row/column rescaling is applied in QMCUR, because none appears in the published
  algorithm.

Expected placement
------------------
The file can be placed, for example, at
``quatica/decomp/qcur_competitors.py``.  Its imports are absolute so it can also be
used directly from a script after installing QuatIca or adding the repository root to
``PYTHONPATH``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import quaternion

from quatica.decomp.qsvd import classical_qsvd
from quatica.utils import (
    quat_frobenius_norm,
    quat_hermitian,
    quat_matmat,
    real_contract,
    real_expand,
)

SamplingMode = Literal["uniform", "length"]

__all__ = [
    "QMCURResult",
    "RQPGLRAMResult",
    "RealProjectorQCURResult",
    "quaternion_pinv_qsvd",
    "qmcur",
    "qmcur_uniform",
    "qmcur_length",
    "rqpglram",
    "real_projector_qcur",
]


# -----------------------------------------------------------------------------
# Basic helpers
# -----------------------------------------------------------------------------


def _validate_quaternion_matrix(A: np.ndarray, *, name: str = "A") -> None:
    if not isinstance(A, np.ndarray) or A.dtype != np.quaternion:
        raise TypeError(f"{name} must be a NumPy array with dtype=np.quaternion.")
    if A.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional; got shape {A.shape}.")
    if min(A.shape) == 0:
        raise ValueError(f"{name} must have nonzero dimensions; got shape {A.shape}.")


def _validate_rank(k: int, m: int, n: int) -> None:
    if not isinstance(k, (int, np.integer)):
        raise TypeError("k must be an integer.")
    if k < 1 or k > min(m, n):
        raise ValueError(f"k must satisfy 1 <= k <= min(m,n); got k={k}, shape=({m},{n}).")


def _components(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    values = quaternion.as_float_array(A)
    return tuple(np.asarray(values[..., j], dtype=float) for j in range(4))  # type: ignore[return-value]


def _from_components(
    A0: np.ndarray,
    A1: np.ndarray,
    A2: np.ndarray,
    A3: np.ndarray,
) -> np.ndarray:
    return quaternion.as_quat_array(np.stack((A0, A1, A2, A3), axis=-1))


def _real_left_matmul(B: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Compute B @ Q for real B and quaternion Q."""
    Qc = quaternion.as_float_array(Q)
    return quaternion.as_quat_array(np.stack([B @ Qc[..., j] for j in range(4)], axis=-1))


def _quat_diag(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    D = np.zeros((values.size, values.size), dtype=np.quaternion)
    for j, value in enumerate(values):
        D[j, j] = quaternion.quaternion(float(value), 0.0, 0.0, 0.0)
    return D


def quaternion_pinv_qsvd(A: np.ndarray, *, rtol: float | None = None) -> np.ndarray:
    """Compute the Moore--Penrose inverse by an economical QuatIca Q-SVD.

    This follows QuatIca's real-block Q-SVD convention, but uses an economical
    real SVD.  This is important for the tall and wide sampled factors occurring
    in CUR: calling the current full Q-SVD would allocate a full ``4m x 4m`` or
    ``4n x 4n`` singular-vector matrix.

    For ``A = U diag(s) V^H``, the returned matrix is
    ``V_r diag(1/s_r) U_r^H``.
    """
    _validate_quaternion_matrix(A)
    m, n = A.shape
    q = min(m, n)

    A_real = real_expand(A)
    U_real, s_real, Vt_real = np.linalg.svd(A_real, full_matrices=False)

    # The real embedding repeats each quaternion singular value four times.
    U = real_contract(U_real[:, : 4 * q], m, q)
    V = real_contract(Vt_real.T[:, : 4 * q], n, q)
    s = np.asarray(s_real[::4][:q], dtype=float)

    if s.size == 0 or s[0] == 0.0:
        return np.zeros((n, m), dtype=np.quaternion)

    if rtol is None:
        tol = np.finfo(float).eps * max(m, n) * float(s[0])
    else:
        if rtol < 0:
            raise ValueError("rtol must be nonnegative.")
        tol = float(rtol) * float(s[0])

    rank = int(np.count_nonzero(s > tol))
    if rank == 0:
        return np.zeros((n, m), dtype=np.quaternion)

    U_r = U[:, :rank]
    V_r = V[:, :rank]
    S_inv = _quat_diag(1.0 / s[:rank])
    return quat_matmat(quat_matmat(V_r, S_inv), quat_hermitian(U_r))


def _relative_error(A: np.ndarray, A_hat: np.ndarray) -> float:
    denominator = float(quat_frobenius_norm(A))
    numerator = float(quat_frobenius_norm(A - A_hat))
    return numerator / denominator if denominator > 0.0 else numerator


# -----------------------------------------------------------------------------
# Wu--Kou--Cai--Yu QMCUR
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class QMCURResult:
    """Factors and sampling information returned by :func:`qmcur`."""

    C: np.ndarray
    U: np.ndarray
    R: np.ndarray
    row_indices: np.ndarray
    column_indices: np.ndarray
    sampling: SamplingMode
    target_rank: int

    def reconstruct(self) -> np.ndarray:
        return quat_matmat(quat_matmat(self.C, self.U), self.R)

    def relative_error(self, A: np.ndarray) -> float:
        return _relative_error(A, self.reconstruct())


def _default_sample_count(k: int) -> int:
    # The paper uses k log(k).  max(k, ...) handles k=1 and prevents undersampling.
    return max(k, int(np.ceil(k * np.log(max(k, 2)))))


def _sampling_probabilities(A: np.ndarray, mode: SamplingMode) -> tuple[np.ndarray, np.ndarray]:
    m, n = A.shape
    if mode == "uniform":
        return np.full(n, 1.0 / n), np.full(m, 1.0 / m)
    if mode != "length":
        raise ValueError("sampling must be 'uniform' or 'length'.")

    Ac = quaternion.as_float_array(A)
    col_energy = np.sum(Ac * Ac, axis=(0, 2))
    row_energy = np.sum(Ac * Ac, axis=(1, 2))

    col_total = float(np.sum(col_energy))
    row_total = float(np.sum(row_energy))
    p_col = col_energy / col_total if col_total > 0.0 else np.full(n, 1.0 / n)
    p_row = row_energy / row_total if row_total > 0.0 else np.full(m, 1.0 / m)
    return p_col, p_row


def _choice_with_possible_zero_probabilities(
    rng: np.random.Generator,
    population: int,
    count: int,
    probabilities: np.ndarray,
    *,
    replace: bool,
) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = probabilities / np.sum(probabilities)

    if replace:
        return np.asarray(
            rng.choice(population, size=count, replace=True, p=probabilities), dtype=int
        )

    count = min(count, population)
    positive = np.flatnonzero(probabilities > 0.0)
    if positive.size >= count:
        return np.asarray(
            rng.choice(population, size=count, replace=False, p=probabilities), dtype=int
        )

    # Degenerate matrices may contain too many zero-energy rows/columns.  Include all
    # positive-probability indices, then fill uniformly from the remaining indices.
    chosen = list(positive)
    remaining = np.setdiff1d(np.arange(population), positive, assume_unique=True)
    fill = rng.choice(remaining, size=count - positive.size, replace=False)
    chosen.extend(np.asarray(fill, dtype=int).tolist())
    rng.shuffle(chosen)
    return np.asarray(chosen, dtype=int)


def qmcur(
    A: np.ndarray,
    k: int,
    *,
    sampling: SamplingMode = "length",
    n_rows: int | None = None,
    n_columns: int | None = None,
    replace: bool = False,
    seed: int | np.random.Generator | None = None,
    pinv_rtol: float | None = None,
) -> QMCURResult:
    """Compute the QMCUR approximation from Wu et al. (2025).

    The sampled factors are actual rows and columns of ``A`` and

    ``U = C^dagger A R^dagger``.

    By default, the number of sampled rows and columns is
    ``ceil(k log(k))``, bounded below by ``k`` and, when sampling without
    replacement, bounded above by the corresponding matrix dimension.
    """
    _validate_quaternion_matrix(A)
    m, n = A.shape
    _validate_rank(k, m, n)

    default_count = _default_sample_count(k)
    n_rows = default_count if n_rows is None else int(n_rows)
    n_columns = default_count if n_columns is None else int(n_columns)
    if n_rows < k or n_columns < k:
        raise ValueError("QMCUR requires at least k sampled rows and k sampled columns.")
    if not replace and (n_rows > m or n_columns > n):
        raise ValueError(
            "Without replacement, n_rows <= m and n_columns <= n are required."
        )

    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    p_col, p_row = _sampling_probabilities(A, sampling)
    J = _choice_with_possible_zero_probabilities(
        rng, n, n_columns, p_col, replace=replace
    )
    I = _choice_with_possible_zero_probabilities(rng, m, n_rows, p_row, replace=replace)

    C = A[:, J].copy()
    R = A[I, :].copy()
    C_pinv = quaternion_pinv_qsvd(C, rtol=pinv_rtol)
    R_pinv = quaternion_pinv_qsvd(R, rtol=pinv_rtol)
    U = quat_matmat(quat_matmat(C_pinv, A), R_pinv)

    return QMCURResult(
        C=C,
        U=U,
        R=R,
        row_indices=I,
        column_indices=J,
        sampling=sampling,
        target_rank=k,
    )


def qmcur_uniform(A: np.ndarray, k: int, **kwargs: Any) -> QMCURResult:
    """Convenience wrapper for uniform QMCUR sampling."""
    return qmcur(A, k, sampling="uniform", **kwargs)


def qmcur_length(A: np.ndarray, k: int, **kwargs: Any) -> QMCURResult:
    """Convenience wrapper for squared row/column-norm QMCUR sampling."""
    return qmcur(A, k, sampling="length", **kwargs)


# -----------------------------------------------------------------------------
# Wei--Wu randomized real-projector QCUR
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class RQPGLRAMResult:
    """Output of Algorithm 1 (RQPGLRAM) in Wei and Wu (2026)."""

    L_tilde: np.ndarray
    R_tilde: np.ndarray
    core: np.ndarray
    U_k: np.ndarray
    singular_values: np.ndarray
    V_k: np.ndarray


@dataclass(frozen=True)
class RealProjectorQCURResult:
    """Output of Algorithm 2 in Wei and Wu (2026).

    ``C`` and ``R`` are real orthonormal factors.  ``U`` is quaternion-valued.
    """

    C: np.ndarray
    U: np.ndarray
    R: np.ndarray
    row_indices: np.ndarray
    column_indices: np.ndarray
    L_tilde: np.ndarray
    R_tilde: np.ndarray
    target_rank: int
    oversample: int
    n_iter: int

    def reconstruct(self) -> np.ndarray:
        U0, U1, U2, U3 = _components(self.U)
        return _from_components(
            self.C @ U0 @ self.R,
            self.C @ U1 @ self.R,
            self.C @ U2 @ self.R,
            self.C @ U3 @ self.R,
        )

    def relative_error(self, A: np.ndarray) -> float:
        return _relative_error(A, self.reconstruct())


def _randomized_svd_real(
    A: np.ndarray,
    rank: int,
    *,
    oversample: int,
    n_iter: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Real Gaussian range finder followed by a small SVD.

    Returns ``U, s, Vt``.  QR is applied between power steps to avoid loss of
    numerical rank.  This is the real RSVD primitive required by RQPGLRAM.
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2:
        raise ValueError("The real RSVD input must be a matrix.")
    m, n = A.shape
    if rank < 1 or rank > min(m, n):
        raise ValueError(f"Invalid RSVD rank {rank} for shape {A.shape}.")
    if oversample < 0 or n_iter < 0:
        raise ValueError("oversample and n_iter must be nonnegative.")

    ell = min(rank + oversample, min(m, n))
    Omega = rng.standard_normal((n, ell))
    Y = A @ Omega
    Q, _ = np.linalg.qr(Y, mode="reduced")

    for _ in range(n_iter):
        Z = A.T @ Q
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y = A @ Qz
        Q, _ = np.linalg.qr(Y, mode="reduced")

    B = Q.T @ A
    U_small, s, Vt = np.linalg.svd(B, full_matrices=False)
    U = Q @ U_small
    return U[:, :rank], s[:rank], Vt[:rank, :]


def rqpglram(
    A: np.ndarray,
    k: int,
    *,
    oversample: int = 10,
    n_iter: int = 2,
    seed: int | np.random.Generator | None = None,
) -> RQPGLRAMResult:
    """Algorithm 1 of Wei and Wu (2026): randomized QPGLRAM.

    The large range-finding problems are real.  Only the small ``k x k`` core is
    factorized with QuatIca's Q-SVD.
    """
    _validate_quaternion_matrix(A)
    m, n = A.shape
    _validate_rank(k, m, n)
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    A0, A1, A2, A3 = _components(A)

    if m >= n:
        # M_R = [A_1^T A_2^T A_3^T A_4^T]^T = vertical stack of components.
        M_R = np.vstack((A0, A1, A2, A3))
        _, _, Vt_R = _randomized_svd_real(
            M_R, k, oversample=oversample, n_iter=n_iter, rng=rng
        )
        R_tilde = Vt_R.T

        M_L = np.hstack(
            (A0 @ R_tilde, A1 @ R_tilde, A2 @ R_tilde, A3 @ R_tilde)
        )
        L_tilde, _, _ = _randomized_svd_real(
            M_L, k, oversample=oversample, n_iter=n_iter, rng=rng
        )
    else:
        # N_L = [A_1 A_2 A_3 A_4]^T.
        N_L = np.hstack((A0, A1, A2, A3)).T
        _, _, Vt_L = _randomized_svd_real(
            N_L, k, oversample=oversample, n_iter=n_iter, rng=rng
        )
        L_tilde = Vt_L.T

        N_R = np.hstack(
            (A0.T @ L_tilde, A1.T @ L_tilde, A2.T @ L_tilde, A3.T @ L_tilde)
        )
        R_tilde, _, _ = _randomized_svd_real(
            N_R, k, oversample=oversample, n_iter=n_iter, rng=rng
        )

    core = _from_components(
        L_tilde.T @ A0 @ R_tilde,
        L_tilde.T @ A1 @ R_tilde,
        L_tilde.T @ A2 @ R_tilde,
        L_tilde.T @ A3 @ R_tilde,
    )
    U_small, singular_values, V_small = classical_qsvd(core, k)
    U_k = _real_left_matmul(L_tilde, U_small)
    V_k = _real_left_matmul(R_tilde, V_small)

    return RQPGLRAMResult(
        L_tilde=L_tilde,
        R_tilde=R_tilde,
        core=core,
        U_k=U_k,
        singular_values=np.asarray(singular_values, dtype=float),
        V_k=V_k,
    )


def _schur_append_inverse(
    A_inv: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: float,
    *,
    tol: float,
) -> np.ndarray:
    """Inverse of ``[[A,b],[c,d]]`` from ``A^{-1}`` via Schur complement."""
    b = np.asarray(b, dtype=float).reshape(-1, 1)
    c = np.asarray(c, dtype=float).reshape(1, -1)
    schur = float(d - (c @ A_inv @ b)[0, 0])
    scale = max(1.0, abs(float(d)), float(np.linalg.norm(b)), float(np.linalg.norm(c)))
    if abs(schur) <= tol * scale:
        raise np.linalg.LinAlgError("Near-singular Schur complement in DEIM update.")

    s_inv = 1.0 / schur
    Aib = A_inv @ b
    cAi = c @ A_inv
    top_left = A_inv + (Aib @ cAi) * s_inv
    top_right = -Aib * s_inv
    bottom_left = -cAi * s_inv
    bottom_right = np.array([[s_inv]])
    return np.block([[top_left, top_right], [bottom_left, bottom_right]])


def _inverse_updated_deim_indices(
    basis: np.ndarray,
    k: int,
    *,
    tol: float = 1e-12,
) -> np.ndarray:
    """DEIM-like index selection used in Algorithm 2 of Wei and Wu (2026).

    The selected interpolation matrix inverse is updated with the Schur-complement
    formula corresponding to the paper's ``shur_inv`` step.  A direct inverse of the
    small selected matrix is used only as a numerical fallback.
    """
    work = np.array(basis[:, :k], dtype=float, copy=True)
    if work.ndim != 2 or work.shape[0] < k or work.shape[1] < k:
        raise ValueError("The DEIM basis must have at least k rows and k columns.")

    selected: list[int] = []
    inverse: np.ndarray | None = None

    for j in range(k):
        magnitude = np.abs(work[:, j])
        if selected:
            magnitude[np.asarray(selected, dtype=int)] = -np.inf
        index = int(np.argmax(magnitude))
        pivot = float(work[index, j])
        if not np.isfinite(magnitude[index]) or abs(pivot) <= tol:
            raise np.linalg.LinAlgError(
                f"DEIM breakdown at step {j}: no nonzero unused pivot was found."
            )
        selected.append(index)

        if j == 0:
            inverse = np.array([[1.0 / pivot]])
        else:
            assert inverse is not None
            previous = np.asarray(selected[:-1], dtype=int)
            b = work[previous, j]
            c = work[index, :j]
            d = work[index, j]
            try:
                inverse = _schur_append_inverse(inverse, b, c, d, tol=tol)
            except np.linalg.LinAlgError:
                small = work[np.ix_(np.asarray(selected, dtype=int), np.arange(j + 1))]
                inverse = np.linalg.inv(small)

        if j + 1 < k:
            indices = np.asarray(selected, dtype=int)
            rhs = work[indices, j + 1]
            coefficients = inverse @ rhs
            work[:, j + 1] -= work[:, : j + 1] @ coefficients

    return np.asarray(selected, dtype=int)


def real_projector_qcur(
    A: np.ndarray,
    k: int,
    *,
    oversample: int = 10,
    n_iter: int = 2,
    seed: int | np.random.Generator | None = None,
    deim_tol: float = 1e-12,
) -> RealProjectorQCURResult:
    """Algorithm 2 of Wei and Wu (2026).

    The function first runs RQPGLRAM, selects ``k`` row and column indices with the
    inverse-updated DEIM rule, forms the real sampled surrogate matrices, and then
    constructs the real-projector approximation

    ``A_hat = C C^T A R^T R = C U R``, with ``U = C^T A R^T``.
    """
    _validate_quaternion_matrix(A)
    m, n = A.shape
    _validate_rank(k, m, n)
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

    stage1 = rqpglram(
        A,
        k,
        oversample=oversample,
        n_iter=n_iter,
        seed=rng,
    )
    p = _inverse_updated_deim_indices(stage1.L_tilde, k, tol=deim_tol)
    q = _inverse_updated_deim_indices(stage1.R_tilde, k, tol=deim_tol)

    A0, A1, A2, A3 = _components(A)

    # Algorithm 2, Step 12: real matrix built from the selected quaternion columns.
    C_sample = np.hstack((A0[:, q], A1[:, q], A2[:, q], A3[:, q]))
    U_C, _, _ = np.linalg.svd(C_sample, full_matrices=False)
    C = U_C[:, :k]

    # Algorithm 2, Steps 14--15: real matrix built from the selected rows.
    R_sample = np.vstack((A0[p, :], A1[p, :], A2[p, :], A3[p, :]))
    U_R, _, _ = np.linalg.svd(R_sample.T, full_matrices=False)
    R = U_R[:, :k].T

    # C and R have orthonormal columns/rows, hence C^dagger=C^T and R^dagger=R^T.
    U = _from_components(
        C.T @ A0 @ R.T,
        C.T @ A1 @ R.T,
        C.T @ A2 @ R.T,
        C.T @ A3 @ R.T,
    )

    return RealProjectorQCURResult(
        C=C,
        U=U,
        R=R,
        row_indices=p,
        column_indices=q,
        L_tilde=stage1.L_tilde,
        R_tilde=stage1.R_tilde,
        target_rank=k,
        oversample=oversample,
        n_iter=n_iter,
    )


# -----------------------------------------------------------------------------
# Minimal executable smoke test
# -----------------------------------------------------------------------------


def _smoke_test() -> None:
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((24, 18, 4))
    A = quaternion.as_quat_array(raw)
    k = 4

    out_uniform = qmcur_uniform(A, k, n_rows=8, n_columns=8, seed=0)
    out_length = qmcur_length(A, k, n_rows=8, n_columns=8, seed=0)
    out_real = real_projector_qcur(A, k, oversample=4, n_iter=1, seed=0)

    print("QMCUR uniform relative error:", out_uniform.relative_error(A))
    print("QMCUR length  relative error:", out_length.relative_error(A))
    print("Real-projector relative error:", out_real.relative_error(A))
    print("Selected real-projector rows:", out_real.row_indices)
    print("Selected real-projector cols:", out_real.column_indices)


if __name__ == "__main__":
    _smoke_test()
