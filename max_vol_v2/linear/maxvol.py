import numpy as np
from scipy.linalg import qr
from .utils import safe_inv
from typing import Optional, Tuple, List, Dict, Union, Any


def _row_update(
        matrix_inv: np.ndarray,
        row_idx: int,
        new_row: np.ndarray,
        old_row: np.ndarray,
        eps: float = 1e-12
) -> Tuple[Optional[np.ndarray], bool]:
    """
    Rank-1 update of inverse matrix after one row replacement derived from Sherman–Morrison formula.

    Parameters:
        matrix_inv: inverse of matrix
        row_idx: index of row
        new_row: new row
        old_row: old row
        eps: tolerance

    Returns:
        - Updated inverse matrix or None
        - Success indicator
    """
    size = matrix_inv.shape[0]
    e_i = np.zeros((size, 1), dtype=matrix_inv.dtype)
    e_i[row_idx, 0] = 1.0
    vT = (new_row - old_row).reshape(1, size)

    matrix_inv_u = matrix_inv @ e_i
    denominator = 1.0 + (vT @ matrix_inv_u)[0, 0]

    if abs(denominator) <= eps:
        return None, False

    top = matrix_inv_u @ (vT @ matrix_inv)
    matrix_inv_new = matrix_inv - top / denominator

    return matrix_inv_new, True


def _col_update(
        matrix_inv: np.ndarray,
        col_idx: int,
        new_col: np.ndarray,
        old_col: np.ndarray,
        eps: float = 1e-12
) -> Tuple[Optional[np.ndarray], bool]:
    """
    Rank-1 update of inverse matrix after one column replacement derived from Sherman–Morrison formula.

    Parameters:
        matrix_inv: inverse of matrix
        col_idx: index of a column
        new_col: new column
        old_col: old column
        eps: tolerance

    Returns:
        - Updated inverse matrix or None
        - Success indicator
    """
    size = matrix_inv.shape[0]
    e_c = np.zeros((size, 1), dtype=matrix_inv.dtype)
    e_c[col_idx, 0] = 1.0
    u = (new_col - old_col).reshape(size, 1)
    vT = e_c.T

    matrix_inv_u = matrix_inv @ u
    denominator = 1.0 + (vT @ matrix_inv_u)[0, 0]

    if abs(denominator) <= eps:
        return None, False

    top = matrix_inv_u @ (vT @ matrix_inv)
    matrix_inv_new = matrix_inv - top / denominator

    return matrix_inv_new, True


def _find_best_candidate(
        matrix: np.ndarray,
        forbidden_indices: List[int],
        axis: int = 0
) -> Tuple[int, int, float]:
    """
    Finds best candidate for given matrix

    Parameters:
        matrix: input matrix
        forbidden_indices: indices of forbidden rows
        axis: axis of matrix
    Returns:
        - best candidate index in first dimension
        - best candidate index in second dimension
        - best candidate (max) value
    """
    abs_matrix = np.abs(matrix)

    # create mask for forbidden indexes
    if axis == 0:  # row mask
        mask = np.ones_like(abs_matrix, dtype=bool)
        mask[forbidden_indices, :] = False
    else:  # column mask
        mask = np.ones_like(abs_matrix, dtype=bool)
        mask[:, forbidden_indices] = False

    if not np.any(mask):
        return 0, 0, 0.0

    # Max values search
    flat_max_idx = np.argmax(np.where(mask, abs_matrix, -np.inf))
    idx1, idx2 = divmod(int(flat_max_idx), abs_matrix.shape[1])
    max_value = abs_matrix[idx1, idx2]

    return idx1, idx2, max_value


def maxvol_greedy(
        matrix: np.ndarray,
        k: int,
        tol: float = 1e-6,
        max_sweeps: int = 20,
        track_history: bool = True,
        rank1_update_eps: float = 1e-6,
) -> Tuple[List[int], List[int], np.ndarray, Dict[str, Any]]:
    """
    Two-sided MaxVol for matrices: select k*k submatrix with large volume.

    Parameters:
        matrix: input matrix A (m, n)
        k: target core size (k <= min(m, n))
        tol: stopping criteria
        max_sweeps: maximum row/column alternating sweeps
        track_history: if True, records accepted core snapshots for external checks
        rank1_update_eps: tolerance for rank-1 update

    Returns:
        - selected row indices (I)
        - selected column indices (J)
        - final core B=A[I, J]
        - dict with info with keys {"row_swaps","col_swaps","iterations","sweeps","history"}
    """
    # paranoid
    if not isinstance(matrix, np.ndarray):
        matrix = np.array(matrix)

    m, n = matrix.shape
    if k <= 0 or k > min(m, n):
        raise ValueError(f"k must be in 1..{min(m, n)}")

    # init via qr with pivoting
    _, _, col_pivots = qr(matrix, pivoting=True)
    _, _, row_pivots = qr(matrix.T, pivoting=True)

    row_indices = list(map(int, row_pivots[:k]))
    col_indices = list(map(int, col_pivots[:k]))

    core_matrix = matrix[np.ix_(row_indices, col_indices)].copy()
    core_inv = safe_inv(core_matrix)

    # Counters for info
    row_swaps = 0
    col_swaps = 0
    sweeps = 0
    history = []

    if track_history:
        history.append((row_indices.copy(), col_indices.copy(), core_matrix.copy()))

    for _ in range(max_sweeps):
        sweep_changed = False

        # Row phase
        while True:
            # C = A[:, J] @ B^{-1}
            coeff_matrix = matrix[:, col_indices] @ core_inv

            p, q, max_coeff = _find_best_candidate(
                coeff_matrix,
                forbidden_indices=row_indices,
                axis=0
            )

            if max_coeff <= 1.0 + tol:
                break

            # Accept swap
            row_indices[q] = int(p)
            row_swaps += 1
            sweep_changed = True

            # Update both matrix and its inverse
            new_row = matrix[p, col_indices].astype(float).copy()
            old_row = core_matrix[q, :].copy()
            core_matrix[q, :] = new_row
            new_inv, success = _row_update(core_inv, q, new_row, old_row, eps=rank1_update_eps)
            core_inv = new_inv if success else safe_inv(core_matrix)

            if track_history:
                history.append((row_indices.copy(), col_indices.copy(), core_matrix.copy()))

        # Column phase
        while True:
            # C' = B^{-1} @ A[I, :]
            coeff_matrix = core_inv @ matrix[row_indices, :]

            q, r, max_coeff = _find_best_candidate(
                coeff_matrix,
                forbidden_indices=col_indices,
                axis=1
            )

            if max_coeff <= 1.0 + tol:
                break

            # Accept swap
            col_indices[q] = int(r)
            col_swaps += 1
            sweep_changed = True

            # Update both matrix and its inverse
            new_col = matrix[row_indices, r].astype(float).reshape(k, 1)
            old_col = core_matrix[:, q].copy().reshape(k, 1)
            core_matrix[:, q] = new_col.ravel()
            new_inv, success = _col_update(core_inv, q, new_col, old_col, eps=rank1_update_eps)
            core_inv = new_inv if success else safe_inv(core_matrix)

            if track_history:
                history.append((row_indices.copy(), col_indices.copy(), core_matrix.copy()))

        sweeps += 1
        if not sweep_changed:
            break

    info = {
        "row_swaps": row_swaps,
        "col_swaps": col_swaps,
        "iterations": row_swaps + col_swaps,
        "sweeps": sweeps,
        "history": history if track_history else None,
    }

    return row_indices, col_indices, core_matrix, info
