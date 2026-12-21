"""Quaternion DEIM-CUR after Xu, Feng, Wei, and Yan (2024).

This module implements the deterministic subset-selection scheme used in

    R. Xu, S. Feng, Y. Wei, and H. Yan,
    "CUR and Generalized CUR Decompositions of Quaternion Matrices and their
    Applications", Numerical Functional Analysis and Optimization 45 (2024),
    234--258.  DOI: 10.1080/01630563.2024.2318602.

The method is the sequential DEIM construction applied independently to the
leading left and right quaternion singular vectors.

QuatIca represents a truncated QSVD as ``A ~= U diag(s) V^H``.  DEIM is run on
``U`` to select rows and on ``V`` to select columns.  The default middle factor
is the least-squares-optimal CUR factor ``C^dagger A R^dagger``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import quaternion

from quatica.decomp.qsvd import classical_qsvd
from quatica.utils import quat_frobenius_norm, quat_matmat

try:  # Support both package import and direct execution from max_vol_v3/.
    from .qcur_competitors_quatica import quaternion_pinv_qsvd
except ImportError:  # pragma: no cover - exercised only for direct script imports
    from qcur_competitors_quatica import quaternion_pinv_qsvd


__all__ = [
    "XuDEIMCURResult",
    "quaternion_deim_indices",
    "xu_deim_qcur",
]


def _validate_quaternion_matrix(A: np.ndarray, *, name: str) -> None:
    if not isinstance(A, np.ndarray) or A.dtype != np.quaternion:
        raise TypeError(f"{name} must be a NumPy array with dtype=np.quaternion.")
    if A.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional; got shape {A.shape}.")
    if min(A.shape) == 0:
        raise ValueError(f"{name} must have nonzero dimensions; got shape {A.shape}.")


def _validate_rank(k: int, m: int, n: int) -> int:
    if not isinstance(k, (int, np.integer)):
        raise TypeError("k must be an integer.")
    k = int(k)
    if not 1 <= k <= min(m, n):
        raise ValueError(
            f"k must satisfy 1 <= k <= min(m, n); got k={k}, shape=({m}, {n})."
        )
    return k


def quaternion_deim_indices(
    basis: np.ndarray,
    k: int | None = None,
    *,
    pinv_rtol: float | None = None,
) -> np.ndarray:
    """Select interpolation indices by sequential quaternion DEIM.

    Parameters
    ----------
    basis
        Quaternion matrix whose linearly independent columns are the ordered
        DEIM basis vectors, usually the leading left or right QSVD vectors.
    k
        Number of indices to select.  By default all basis columns are used.
    pinv_rtol
        Relative tolerance passed to the quaternion Moore--Penrose inverse.

    Returns
    -------
    numpy.ndarray
        A length-``k`` integer array of distinct, zero-based row indices.

    Notes
    -----
    At step ``j`` the interpolation coefficients solve

    ``basis[p[:j], :j] c = basis[p[:j], j]``

    and the next index is the location of the largest quaternion modulus in
    ``basis[:, j] - basis[:, :j] c``.  The multiplication order is intentional:
    quaternion multiplication is noncommutative.
    """
    _validate_quaternion_matrix(basis, name="basis")
    rows, columns = basis.shape

    if k is None:
        k = columns
    if not isinstance(k, (int, np.integer)):
        raise TypeError("k must be an integer or None.")
    k = int(k)
    if not 1 <= k <= min(rows, columns):
        raise ValueError(
            "k must satisfy 1 <= k <= min(basis.shape); "
            f"got k={k}, shape={basis.shape}."
        )

    indices = np.empty(k, dtype=int)
    indices[0] = int(np.argmax(np.abs(basis[:, 0])))

    for j in range(1, k):
        sampled_basis = basis[indices[:j], :j]
        sampled_vector = basis[indices[:j], j : j + 1]
        coefficients = quat_matmat(
            quaternion_pinv_qsvd(sampled_basis, rtol=pinv_rtol),
            sampled_vector,
        )
        residual = basis[:, j : j + 1] - quat_matmat(
            basis[:, :j], coefficients
        )

        # Mathematically the residual vanishes at previous interpolation points.
        # Mask them explicitly to retain distinct indices under roundoff.
        magnitudes = np.abs(residual[:, 0]).astype(float, copy=True)
        magnitudes[indices[:j]] = -np.inf
        next_index = int(np.argmax(magnitudes))
        peak = magnitudes[next_index]
        if not np.isfinite(peak) or peak <= 0.0:
            raise np.linalg.LinAlgError(
                "DEIM could not find a new interpolation index; the supplied "
                "basis appears rank deficient."
            )
        indices[j] = next_index

    return indices


@dataclass(frozen=True)
class XuDEIMCURResult:
    """Factors and selected indices returned by :func:`xu_deim_qcur`."""

    C: np.ndarray
    U: np.ndarray
    R: np.ndarray
    row_indices: np.ndarray
    column_indices: np.ndarray
    intersection: np.ndarray
    singular_values: np.ndarray
    target_rank: int

    def reconstruct(self) -> np.ndarray:
        """Return the quaternion CUR product ``C U R``."""
        return quat_matmat(quat_matmat(self.C, self.U), self.R)

    def relative_error(self, A: np.ndarray) -> float:
        """Return ``||A - C U R||_F / ||A||_F``."""
        _validate_quaternion_matrix(A, name="A")
        if A.shape != (self.C.shape[0], self.R.shape[1]):
            raise ValueError(
                f"A has shape {A.shape}, expected "
                f"({self.C.shape[0]}, {self.R.shape[1]})."
            )
        denominator = float(quat_frobenius_norm(A))
        numerator = float(quat_frobenius_norm(A - self.reconstruct()))
        return numerator / denominator if denominator > 0.0 else numerator


def xu_deim_qcur(
    A: np.ndarray,
    k: int,
    *,
    pinv_rtol: float | None = None,
) -> XuDEIMCURResult:
    """Compute the rank-``k`` quaternion DEIM-CUR approximation.

    The algorithm is:

    1. compute the rank-``k`` QSVD ``A ~= U_k S_k V_k^H``;
    2. apply quaternion DEIM to ``U_k`` and ``V_k``;
    3. form actual columns ``C = A[:, J]`` and rows ``R = A[I, :]``;
    4. form the least-squares middle factor ``C^dagger A R^dagger``.

    Indices in the returned result are zero-based Python indices.
    """
    _validate_quaternion_matrix(A, name="A")
    m, n = A.shape
    k = _validate_rank(k, m, n)

    left_basis, singular_values, right_basis = classical_qsvd(A, k)
    row_indices = quaternion_deim_indices(
        left_basis, k, pinv_rtol=pinv_rtol
    )
    column_indices = quaternion_deim_indices(
        right_basis, k, pinv_rtol=pinv_rtol
    )

    C = A[:, column_indices].copy()
    R = A[row_indices, :].copy()
    intersection = A[np.ix_(row_indices, column_indices)].copy()

    C_pinv = quaternion_pinv_qsvd(C, rtol=pinv_rtol)
    R_pinv = quaternion_pinv_qsvd(R, rtol=pinv_rtol)
    middle = quat_matmat(quat_matmat(C_pinv, A), R_pinv)

    return XuDEIMCURResult(
        C=C,
        U=middle,
        R=R,
        row_indices=row_indices,
        column_indices=column_indices,
        intersection=intersection,
        singular_values=np.asarray(singular_values, dtype=float).copy(),
        target_rank=k,
    )
