import time
import numpy as np
from quatica.utils import quat_matmat, quat_frobenius_norm
from quatica.decomp.qsvd import classical_qsvd_full
from .utils import quat_safe_pinv, qr_qua_pivot
from typing import Optional, Tuple, List, Dict, Union, Any, Literal


def quat_volume(matrix: np.ndarray) -> float:
    """
    Quaternion volume - product of all singular values
    
    Parameters:
        matrix: quaternion matrix
        
    Returns:
        - volume
    """
    if matrix.size == 0:
        return 0.0

    _, s, _ = classical_qsvd_full(matrix)
    return float(np.prod(s))


def quat_log_volume(matrix: np.ndarray) -> float:
    """
    Quaternion log-volume - sum of logarithms of all singular values.
    """
    _, s, _ = classical_qsvd_full(matrix)
    s = np.asarray(s, dtype=float)
    if np.any(~np.isfinite(s)) or np.any(s <= 0.0):
        return -np.inf
    return float(np.sum(np.log(s)))


def init_by_norms(A: np.ndarray, k: int):
    """
    Greedy-style init:
      - choose J as top-k column norms
      - choose I as top-k row norms restricted to J
    """
    m, n = A.shape

    # column norms
    col_norms = []
    for j in range(n):
        col_norms.append((j, float(quat_frobenius_norm(A[:, j:j + 1]))))
    col_norms.sort(key=lambda t: t[1], reverse=True)
    J = [j for j, _ in col_norms[:k]]

    # row norms on selected columns
    row_norms = []
    for i in range(m):
        row_norms.append((i, float(quat_frobenius_norm(A[i:i + 1, J]))))
    row_norms.sort(key=lambda t: t[1], reverse=True)
    I = [i for i, _ in row_norms[:k]]

    return I, J

def gmva(
        matrix: np.ndarray,
        k: int,
        tol: float = 1e-6,
        h: int = 2,
        max_sweeps: int = 20,
        track_history: bool = True,
        pinv_max_iter: int = 100,
        init_strategy: Literal["norm", "qr"] = "qr",
        log_volume: bool = True,
        verbose: bool = False,
) -> Tuple[List[int], List[int], np.ndarray, Dict[str, Any]]:
    """
    Alternating h-Greedy Maximal Volume Algorithm for quaternion matrices

    Parameters:
        matrix: input matrix of shape (m, n)
        k: target core size (k <= min(m, n))
        tol: stopping criteria
        h: number of greedy candidates per phase.
        max_sweeps: maximum row/column alternating sweeps
        track_history: if True, records selected row indices, selected column indices and core
        pinv_max_iter: max amount of iterations for Newton-Schulz Pseudoinverse solver
        init_strategy: how to choose initial rows/columns (via norms or pivots from qr decomposition)
        log_volume: if True, uses log-volume as the objective function

    Returns:
        - selected row indices (I)
        - selected column indices (J)
        - final core B=A[I, J]
        - dict with info with keys {"row_swaps","col_swaps","iterations","sweeps","elapsed_time","history"}
    """
    execution_start = time.perf_counter()

    m, n = matrix.shape[0], matrix.shape[1]

    if verbose:
        print("Start initialization")
    
    row_indices, col_indices = list(range(k)), list(range(k))

    if init_strategy == "norm":
        row_indices, col_indices = init_by_norms(matrix, k)

    if init_strategy == "qr":
        _, _, col_pivots = qr_qua_pivot(matrix, rank=k, compute_q=False)
        _, _, row_pivots = qr_qua_pivot(matrix.T, rank=k, compute_q=False)

        row_indices = list(map(int, row_pivots[:k]))
        col_indices = list(map(int, col_pivots[:k]))
    
    if verbose:
        print(f"Initialized within {time.perf_counter() - execution_start}")
    
    vol_func = quat_volume
    if log_volume:
        vol_func = quat_log_volume

    core_matrix = matrix[np.ix_(row_indices, col_indices)].copy()

    row_swaps = 0
    col_swaps = 0
    sweeps = 0
    history = []

    for _ in range(max_sweeps):
        improved = False

        # Row phase
        core_matrix_pinv = quat_safe_pinv(core_matrix, max_iter=pinv_max_iter)
        B = quat_matmat(matrix[:, col_indices], core_matrix_pinv)
        absB = np.abs(B)

        row_mask = np.ones_like(absB, dtype=bool)
        base_vol = vol_func(core_matrix)

        for greedy_step in range(h):

            flat_idx = np.argmax(np.where(row_mask, absB, -np.inf))
            p, q = divmod(int(flat_idx), k)

            if absB[p, q] <= 1.0 + tol:
                break

            row_indices_try = row_indices.copy()
            row_indices_try[q] = int(p)
            core_matrix_try = matrix[np.ix_(row_indices_try, col_indices)]

            if vol_func(core_matrix_try) > base_vol + 1e-12:
                row_indices[:] = row_indices_try
                core_matrix = core_matrix_try
                row_swaps += 1
                improved = True

                if track_history:
                    history.append((row_indices.copy(), col_indices.copy(), core_matrix.copy()))

                break

            row_mask[:, q] = False

        # Column Phase
        core_matrix_pinv = quat_safe_pinv(core_matrix, max_iter=pinv_max_iter)
        C = quat_matmat(core_matrix_pinv, matrix[row_indices, :])
        absC = np.abs(C)

        base_vol = vol_func(core_matrix)
        col_mask = np.ones_like(absC, dtype=bool)

        for greedy_step in range(h):

            flat_idx = np.argmax(np.where(col_mask, absC, -np.inf))
            i, j = divmod(int(flat_idx), n)

            if absC[i, j] <= 1.0 + tol:
                break

            col_indices_try = col_indices.copy()
            col_indices_try[i] = int(j)
            core_matrix_try = matrix[np.ix_(row_indices, col_indices_try)]

            if vol_func(core_matrix_try) > base_vol + 1e-12:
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
        "elapsed_time": time.perf_counter() - execution_start,
        "history": history if track_history else None,
    }

    return row_indices, col_indices, core_matrix, info
