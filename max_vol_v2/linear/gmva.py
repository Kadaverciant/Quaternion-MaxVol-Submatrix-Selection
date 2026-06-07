import numpy as np
from scipy.linalg import qr
from .utils import safe_inv
from typing import Optional, Tuple, List, Dict, Union, Any


def real_volume(matrix: np.ndarray) -> float:
    """
    Volume - product of singular values.

    Parameters:
        matrix: quaternion matrix

    Returns:
        - volume
    """
    if matrix.size == 0:
        return 0.0

    _, s, _ = np.linalg.svd(matrix, full_matrices=False)
    return float(np.prod(s))


def gmva(
        matrix: np.ndarray,
        k: int,
        tol: float = 1e-6,
        h: int = 2,
        max_sweeps: int = 20,
        track_history: bool = True,
) -> Tuple[List[int], List[int], np.ndarray, Dict[str, Any]]:
    """
    Alternating h-Greedy Maximal Volume Algorithm

    Parameters:
        matrix: input matrix of shape (m, n)
        k: target core size (k <= min(m, n))
        tol: stopping criteria
        h: number of greedy candidates per phase.
        max_sweeps: maximum row/column alternating sweeps
        track_history: if True, records selected row indices, selected column indices and core

    Returns:
        - selected row indices (I)
        - selected column indices (J)
        - final core B=A[I, J]
        - dict with info with keys {"row_swaps","col_swaps","iterations","sweeps","B_history"}
    """
    m, n = matrix.shape

    # init via qr with pivoting
    _, _, col_pivots = qr(matrix, pivoting=True)
    _, _, row_pivots = qr(matrix.T, pivoting=True)

    row_indices = list(map(int, row_pivots[:k]))
    col_indices = list(map(int, col_pivots[:k]))

    core_matrix = matrix[np.ix_(row_indices, col_indices)].copy()

    row_swaps = 0
    col_swaps = 0
    sweeps = 0
    history = []

    for _ in range(max_sweeps):
        improved = False

        # Row Phase
        core_matrix_inv = safe_inv(core_matrix)
        B = matrix[:, col_indices] @ core_matrix_inv
        absB = np.abs(B)

        base_vol = real_volume(core_matrix)
        row_mask = np.ones_like(absB, dtype=bool)

        for greedy_step in range(h):

            flat_idx = np.argmax(np.where(row_mask, absB, -np.inf))
            p, q = divmod(int(flat_idx), k)

            if absB[p, q] <= 1.0 + tol:
                break

            row_indices_try = row_indices.copy()
            row_indices_try[q] = int(p)
            core_matrix_try = matrix[np.ix_(row_indices_try, col_indices)]

            if real_volume(core_matrix_try) > base_vol:
                row_indices[:] = row_indices_try
                core_matrix = core_matrix_try
                row_swaps += 1
                improved = True

                if track_history:
                    history.append((row_indices.copy(), col_indices.copy(), core_matrix.copy()))

                break

            row_mask[:, q] = False

        # Column Phase
        core_matrix_inv = safe_inv(core_matrix)
        C = core_matrix_inv @ matrix[row_indices, :]
        absC = np.abs(C)

        base_vol = real_volume(core_matrix)
        col_mask = np.ones_like(absC, dtype=bool)

        for greedy_step in range(h):

            flat_idx = np.argmax(np.where(col_mask, absC, -np.inf))
            i, j = divmod(int(flat_idx), n)

            if absC[i, j] <= 1.0 + tol:
                break

            col_indices_try = col_indices.copy()
            col_indices_try[i] = int(j)
            core_matrix_try = matrix[np.ix_(row_indices, col_indices_try)]

            if real_volume(core_matrix_try) > base_vol:
                col_indices[:] = col_indices_try
                core_matrix = core_matrix_try
                col_swaps += 1
                improved = True

                if track_history:
                    history.append((row_indices.copy(), col_indices.copy(), core_matrix.copy()))

                break

            col_mask[i, :] = False

        sweeps += 1
        if not improved:
            break

    info = {
        "row_swaps": row_swaps,
        "col_swaps": col_swaps,
        "iterations": row_swaps + col_swaps,
        "sweeps": sweeps,
        "history": history if track_history else None,
    }

    return row_indices, col_indices, core_matrix, info
