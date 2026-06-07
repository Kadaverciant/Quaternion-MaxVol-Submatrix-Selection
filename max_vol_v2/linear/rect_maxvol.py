import numpy as np
from numpy.linalg import norm
from .utils import safe_inv
from typing import Optional, Tuple, List, Dict, Union, Any

def _pinv_append_row_update(
        matrix_dag: np.ndarray,
        new_row: np.ndarray,
        matrix: np.ndarray,
        eps: float = 1e-12
) -> Tuple[Optional[np.ndarray], bool]:
    """
    Rank-1 update of Moore–Penrose pseudoinverse after
    appending one row to matrix.

    Parameters:
        matrix_dag : current pseudoinverse
        new_row : appended row
        matrix : current matrix
        eps : tolerance for degeneracy check

    Returns:
        - Updated pseudoinverse or None
        - Success flag
    """
    a = new_row.reshape(-1, 1)
    c = (matrix_dag @ (matrix_dag.T @ a))
    s = matrix @ c
    d = float(1.0 + (a.T @ c))

    if d <= eps:
        return None, False

    left_block = matrix_dag - (c @ s.T) / d
    right_block = c / d
    matrix_dag_new = np.hstack([left_block, right_block])
    return matrix_dag_new, True

def rect_maxvol(
        matrix: np.ndarray,
        row_indices: List[int],
        col_indices: List[int],
        tau: float = 2.0,
        r_max: int = None,
        track_history: bool = True,
        rank1_update_eps: float = 1e-6,
)-> Tuple[List[int], List[int], np.ndarray, Dict[str, Any]]:
    """
    Rectangular MaxVol for matrices: append rows to have max volume.

    Parameters:
        matrix: input matrix A (m, n)
        row_indices: selected row indices (I)
        col_indices: selected column indices (J)
        tau : stopping threshold
        r_max : maximum number of rows
        track_history: if True, records selected row indices, selected column indices and core
        rank1_update_eps: tolerance for rank-1 update

    Returns:
        - updates selected row indices (I)
        - selected column indices (J)
        - final core B=A[I, J]
        - dict with info with keys {"iterations","history"}
    """
    m, n = matrix.shape
    k = len(col_indices)
    if r_max is None:
        r_max = min(m, 10 * k)

    core_matrix = matrix[np.ix_(row_indices, col_indices)].copy()
    core_matrix_dag = safe_inv(core_matrix)

    history = []
    if track_history:
        history.append((row_indices.copy(), col_indices.copy(), core_matrix.copy()))

    while len(row_indices) < r_max:
        F = matrix[:, col_indices] @ core_matrix_dag
        row_norms = norm(F, axis=1)

        mask = np.ones(m, dtype=bool)
        mask[row_indices] = False
        if not np.any(mask):
            break
        p = int(np.argmax(np.where(mask, row_norms, -np.inf)))
        worst_val = row_norms[p]

        if worst_val <= tau:
            break

        new_row = matrix[p, col_indices].astype(float).copy()
        core_matrix_dag_new, success = _pinv_append_row_update(core_matrix_dag, new_row, core_matrix, eps=rank1_update_eps)
        core_matrix = np.vstack([core_matrix, new_row])
        core_matrix_dag = core_matrix_dag_new if success else safe_inv(core_matrix)

        row_indices.append(int(p))

        if track_history:
            history.append((row_indices.copy(), col_indices.copy(), core_matrix.copy()))

    info = {
        "iterations": len(history),
        "history": history if track_history else None,
    }

    return row_indices, col_indices, core_matrix, info
