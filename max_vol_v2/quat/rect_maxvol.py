import time
import numpy as np
import quaternion
from quatica.utils import quat_matmat, quat_frobenius_norm
from .utils import _complex_blocks_to_quat, quat_phi_square, quat_safe_pinv
from typing import Optional, Tuple, List, Dict, Literal, Any


def _pinv_append_row_update_quat(
        matrix_dag: quaternion,
        new_row: quaternion,
        matrix: quaternion,
        eps: float = 1e-12
) -> Tuple[Optional[quaternion], bool]:
    """
    Rank-1 update of quaternion Moore–Penrose pseudoinverse after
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
    a = np.conjugate(new_row).reshape(-1, 1)
    a_h = np.conjugate(a).T

    matrix_dag_h = np.conjugate(matrix_dag).T

    c = quat_matmat(matrix_dag, quat_matmat(matrix_dag_h, a))
    s = quat_matmat(matrix, c)

    d_q = quaternion.quaternion(1, 0, 0, 0) + quat_matmat(a_h, c)[0, 0]

    if quat_frobenius_norm(d_q) <= eps:
        return None, False

    d_inv = d_q.inverse()
    c_d_inv = c * d_inv

    left_block = matrix_dag - quat_matmat(c_d_inv, np.conjugate(s).T)
    right_block = c_d_inv

    matrix_dag_new = np.hstack([left_block, right_block])
    return matrix_dag_new, True


def rect_maxvol(
        matrix: quaternion,
        row_indices: List[int],
        col_indices: List[int],
        tau: float = 2.0,
        r_max: int = None,
        track_history: bool = True,
        rank1_update_eps: float = 1e-6,
        pinv_max_iter: int = 100,
        pinv_init: Literal["auto", "newton_schulz", "svd"] = "newton_schulz",
) -> Tuple[List[int], List[int], quaternion, Dict[str, Any]]:
    """
    Rectangular MaxVol for quaternion matrices: append rows to have max volume.

    Parameters:
        matrix: input matrix A (m, n)
        row_indices: selected row indices (I)
        col_indices: selected column indices (J)
        tau : stopping threshold
        r_max : maximum number of rows
        track_history: if True, records selected row indices, selected column indices and core
        rank1_update_eps: tolerance for rank-1 update
        pinv_max_iter: maximum number of Newton-Schulz iterations
        pinv_init: method for the starting core B. "auto" selects SVD when
            cond_2(Phi(B)) >= 1 / sqrt(machine epsilon) and Newton-Schulz
            otherwise. Both methods use rank-one updates when appending rows.

    Returns:
        - updates selected row indices (I)
        - selected column indices (J)
        - final core B=A[I, J]
        - info includes the method used in "pinv_init", the initial
          "core_condition" (None for explicit methods), update counts,
          iterations, elapsed time and history.
    """
    m, n = matrix.shape
    k = len(col_indices)
    execution_start = time.perf_counter()

    if r_max is None:
        r_max = min(m, 10 * k)

    core_matrix = matrix[np.ix_(row_indices, col_indices)].copy()

    core_condition = None
    if pinv_init in ("auto", "svd"):
        phi_core = quat_phi_square(core_matrix)
    if pinv_init == "auto":
        core_condition = float(np.linalg.cond(phi_core))
        threshold = 1 / np.sqrt(np.finfo(float).eps)
        pinv_init = "svd" if core_condition >= threshold else "newton_schulz"

    if pinv_init == "svd":
        # Phi(B)^dagger has shape (2k, 2r). Its top blocks encode B^dagger.
        r = len(row_indices)
        dag = np.linalg.pinv(phi_core)
        core_matrix_dag = _complex_blocks_to_quat(dag[:k, :r], dag[:k, r:])
    elif pinv_init == "newton_schulz":
        core_matrix_dag = quat_safe_pinv(core_matrix, max_iter=pinv_max_iter)
    else:
        raise ValueError(f"Unknown pseudoinverse initialization: {pinv_init!r}")
    rank1_updates = 0
    pinv_recomputations = 0

    history = []
    if track_history:
        history.append((row_indices.copy(), col_indices.copy(), core_matrix.copy()))

    while len(row_indices) < r_max:
        # F = A[:,J] @ B_dag
        F = quat_matmat(matrix[:, col_indices], core_matrix_dag)  # (m × r)

        # Row norms
        row_norms = np.array(
            [quat_frobenius_norm(F[i:i + 1, :]) for i in range(m)]
        )

        mask = np.ones(m, dtype=bool)
        mask[row_indices] = False

        if not np.any(mask):
            break

        p = int(np.argmax(np.where(mask, row_norms, -np.inf)))
        worst_val = row_norms[p]

        if worst_val <= tau:
            break

        new_row = matrix[p, col_indices].copy()

        core_matrix_dag_new, success = _pinv_append_row_update_quat(
            core_matrix_dag,
            new_row,
            core_matrix,
            eps=rank1_update_eps,
        )

        core_matrix = np.vstack([core_matrix, new_row])
        if success:
            core_matrix_dag = core_matrix_dag_new
            rank1_updates += 1
        else:
            core_matrix_dag = quat_safe_pinv(core_matrix, max_iter=pinv_max_iter)
            pinv_recomputations += 1

        row_indices.append(p)

        if track_history:
            history.append((row_indices.copy(), col_indices.copy(), core_matrix.copy()))

    info = {
        "pinv_init": pinv_init,
        "core_condition": core_condition,
        "rank1_updates": rank1_updates,
        "pinv_recomputations": pinv_recomputations,
        "iterations": len(row_indices),
        "elapsed_time": time.perf_counter() - execution_start,
        "history": history if track_history else None,
    }

    return row_indices, col_indices, core_matrix, info
