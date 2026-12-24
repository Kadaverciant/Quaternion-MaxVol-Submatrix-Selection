import time
import numpy as np
from quaternion import quaternion
from quatica.utils import quat_matmat, quat_frobenius_norm
from .utils import quat_safe_pinv, quat_inv_via_phi, quat_phi_square, Profiler, qr_qua_pivot
from typing import Optional, Tuple, List, Dict, Union, Any, Literal


def _core_singular_ratio(core: np.ndarray) -> float:
    """Return sigma_min / sigma_max of Phi(core), treating a zero core as singular."""
    embedded = quat_phi_square(core)
    if not np.isfinite(embedded).all():
        return np.nan
    s = np.linalg.svd(embedded, compute_uv=False)
    if not np.isfinite(s).all():
        return np.nan
    return float(s[-1] / s[0]) if s[0] > 0 else 0.0


def _qr_indices(matrix: np.ndarray, k: int) -> List[int]:
    _, _, pivots = qr_qua_pivot(matrix, rank=k, compute_q=False)
    if len(pivots) < k:
        raise np.linalg.LinAlgError(f"Quaternion QR returned fewer than k={k} pivots")
    return list(map(int, pivots[:k]))


def _check_initial_core(matrix, k, rows, columns, init_strategy):
    """Check the proposed intersection, retrying once with rows chosen on A[:, J]."""
    cutoff = float(2 * k * np.finfo(float).eps)
    core = matrix[np.ix_(rows, columns)]
    first_ratio = ratio = _core_singular_ratio(core)
    reselected = not np.isfinite(ratio) or ratio <= cutoff
    if reselected:
        # QR initialization already computed the column pivots of A.
        if init_strategy != "qr":
            columns = _qr_indices(matrix, k)
        C = matrix[:, columns]
        rows = _qr_indices(C.conj().T, k)
        core = C[rows, :]
        ratio = _core_singular_ratio(core)
        if not np.isfinite(ratio) or ratio <= cutoff:
            raise np.linalg.LinAlgError(
                f"Numerically singular initial core at k={k} after sequential QR "
                f"(first ratio={first_ratio:.3e}, retry ratio={ratio:.3e}, "
                f"required ratio > {cutoff:.3e})"
            )
    return rows, columns, core, {
        "first_ratio": first_ratio,
        "accepted_ratio": ratio,
        "cutoff": cutoff,
        "reselected": reselected,
    }


def _row_update_quat(
        matrix_inv: np.ndarray,
        row_idx: int,
        new_row: np.ndarray,
        old_row: np.ndarray,
        eps: float = 1e-12
) -> Tuple[Optional[np.ndarray], bool]:
    """
    Rank-1 update of inverse quaternion matrix after one row replacement derived from Sherman–Morrison
    formula for quaternions.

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

    e = np.zeros((size, 1), dtype=matrix_inv.dtype)
    e[row_idx, 0] = quaternion(1, 0, 0, 0)

    delta = (new_row - old_row).reshape(1, size)  # b* - a_i*

    c = quat_matmat(matrix_inv, e)  # A_inv @ e_i
    d = quaternion(1, 0, 0, 0) + quat_matmat(delta, c)[0, 0]  # 1 + (b - a_i) @ A_inv @ e_i

    if abs(d) <= eps:
        return None, False

    d_inv = d.inverse()  # (1 + (b* - a_i*) @ A_inv @ e_i)^{-1}

    sub = quat_matmat(c * d_inv, quat_matmat(delta,
                                             matrix_inv))  # A_inv @ e_i @ (1 + (b* - a_i*) @ A_inv @ e_i)^{-1} @ A_inv
    matrix_inv_new = matrix_inv - sub

    return matrix_inv_new, True


def _col_update_quat(
        matrix_inv: np.ndarray,
        col_idx: int,
        new_col: np.ndarray,
        old_col: np.ndarray,
        eps: float = 1e-12
) -> Tuple[Optional[np.ndarray], bool]:
    """
        Rank-1 update of inverse quaternion matrix after one column replacement derived
        from Sherman–Morrison formula for quaternion.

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

    e = np.zeros((size, 1), dtype=matrix_inv.dtype)
    e[col_idx, 0] = quaternion(1, 0, 0, 0)
    e_h = np.conjugate(e).T  # e_i^*

    delta = (new_col - old_col).reshape(size, 1)  # b - a_i

    c = quat_matmat(matrix_inv, delta)  # A_inv @ (b - a_i)
    d = quaternion(1, 0, 0, 0) + quat_matmat(e_h, c)[0, 0]  # 1 + e_i^* @ A_inv @ (b - a_i)

    if abs(d) <= eps:
        return None, False

    d_inv = d.inverse()  # (1 + e_i^* @ A_inv @ (b - a_i))^{-1}

    sub = quat_matmat(c * d_inv, quat_matmat(e_h,
                                             matrix_inv))  # A_inv @ (b - a_i) @ (1 + e_i^* @ A_inv @ (b - a_i))^{-1} @ e_i^* @ A_inv
    matrix_inv_new = matrix_inv - sub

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
        tol: float = 1e-2,
        max_sweeps: int = 20,
        track_history: bool = True,
        use_rank1_update: bool = True,
        rank1_update_eps: float = 1e-12,
        inverse_strategy: Literal["Phi", "pinv"] = "Phi",
        init_strategy: Literal["norm", "qr"] = "qr",
        enable_profiling: bool = False,
        pinv_max_iter: int = 100,
        verbose: bool = False,
) -> Tuple[List[int], List[int], np.ndarray, Dict[str, Any]]:
    """
    Two-sided MaxVol for quaternion matrices: select k*k submatrix with large volume.

    Before the first inverse, require sigma_min(Phi(B)) / sigma_max(Phi(B))
    to be finite and greater than 2*k*machine epsilon. On failure, select
    columns J by pivoted quaternion QR of A and rows I by pivoted quaternion
    QR of A[:, J]^*. Raise LinAlgError if the new core also fails at this k.

    Parameters:
        matrix: input matrix A (m, n)
        k: target core size (k <= min(m, n))
        tol: stopping criteria
        max_sweeps: maximum row/column alternating sweeps
        track_history: if True, records selected row indices, selected column indices and core
        use_rank1_update: if True, uses rank-1 update to update core matrix. Use Phi inverse strategy in that case.
        rank1_update_eps: tolerance for rank-1 update
        inverse_strategy: if pinv, uses Newton-Schulz Pseudoinverse to update core matrix. If Phi - converts it in C^{2m, 2n} matrix and calculate inverse via np.linalg.inv
        init_strategy: how to choose initial rows/columns (via norms or pivots from qr decomposition)
        enable_profiling: if True, enables profiling
        pinv_max_iter: max amount of iterations for Newton-Schulz Pseudoinverse solver

    Returns:
        - selected row indices (I)
        - selected column indices (J)
        - final core B=A[I, J]
        - info contains swap counts, sweeps, elapsed time, history and
          initialization (first_ratio, accepted_ratio, cutoff, reselected).
    """
    m, n = matrix.shape
    if k <= 0 or k > min(m, n):
        raise ValueError(f"k must be in 1..{min(m, n)}")
    if init_strategy not in ("norm", "qr"):
        raise ValueError("init_strategy must be 'norm' or 'qr'")

    prof = Profiler() if enable_profiling else None
    execution_start = time.perf_counter()

    def pmatmat(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        if prof is None:
            return quat_matmat(A, B)
        t0 = time.perf_counter()
        out = quat_matmat(A, B)
        prof.add_time("quat_matmat", time.perf_counter() - t0)
        return out

    def psafe_pinv(A: np.ndarray) -> np.ndarray:
        if prof is None:
            return quat_safe_pinv(A, max_iter=pinv_max_iter)
        t0 = time.perf_counter()
        out = quat_safe_pinv(A, max_iter=pinv_max_iter)
        prof.add_time("quat_safe_pinv_total", time.perf_counter() - t0)
        return out

    def pquat_inv_via_phi(A: np.ndarray, *, allow_pinv: bool = True) -> np.ndarray:
        if prof is not None:
            t0 = time.perf_counter()
        out = quat_inv_via_phi(A, allow_pinv=allow_pinv)
        if prof is not None:
            prof.add_time("quat_inv_via_phi_total", time.perf_counter() - t0)
        return out

    def p_find_best_candidate(M: np.ndarray, forbidden_indices: List[int], axis: int) -> Tuple[int, int, float]:
        if prof is None:
            return _find_best_candidate(M, forbidden_indices, axis)
        t0 = time.perf_counter()
        out = _find_best_candidate(M, forbidden_indices, axis)
        prof.add_time("scan_coefficients", time.perf_counter() - t0)
        return out

    def p_col_norm(j: int) -> float:
        if prof is None:
            return float(quat_frobenius_norm(matrix[:, j:j + 1]))
        t0 = time.perf_counter()
        val = float(quat_frobenius_norm(matrix[:, j:j + 1]))
        prof.add_time("scan_init_norms", time.perf_counter() - t0)
        return val

    def p_row_norm_on_J(i: int, J_idx: List[int]) -> float:
        if prof is None:
            return float(quat_frobenius_norm(matrix[i:i + 1, J_idx]))
        t0 = time.perf_counter()
        val = float(quat_frobenius_norm(matrix[i:i + 1, J_idx]))
        prof.add_time("scan_init_norms", time.perf_counter() - t0)
        return val

    if verbose:
        print("Start initialization")

    if init_strategy == "norm":
        # Initial J: top-k column norms
        if prof is not None:
            t0 = time.perf_counter()
        col_norms = [(j, p_col_norm(j)) for j in range(n)]
        col_norms.sort(key=lambda t: t[1], reverse=True)
        col_indices = [t[0] for t in col_norms[:k]]
        if prof is not None:
            prof.add_time("scan_init_total", time.perf_counter() - t0)

        # Initial I: top-k row norms restricted to selected columns
        if prof is not None:
            t0 = time.perf_counter()
        row_norms = [(i, p_row_norm_on_J(i, col_indices)) for i in range(m)]
        row_norms.sort(key=lambda t: t[1], reverse=True)
        row_indices = [t[0] for t in row_norms[:k]]
        if prof is not None:
            prof.add_time("scan_init_total", time.perf_counter() - t0)
    else:
        if prof is not None:
            t0 = time.perf_counter()
        col_indices = _qr_indices(matrix, k)
        row_indices = _qr_indices(matrix.T, k)
        if prof is not None:
            prof.add_time("qr_init_total", time.perf_counter() - t0)

    if prof is not None:
        t0 = time.perf_counter()
    row_indices, col_indices, core_matrix, initialization = _check_initial_core(
        matrix, k, row_indices, col_indices, init_strategy
    )
    if prof is not None:
        prof.add_time("initial_core_check", time.perf_counter() - t0)

    if verbose:
        print(f"Initialized within {time.perf_counter() - execution_start}")

    first_inverse_start = time.perf_counter()
    if inverse_strategy == "pinv":
        inverse_func = psafe_pinv
        inverse_name_recomputations = "pinv_recomputations"
        core_inv = psafe_pinv(core_matrix)
    else:
        inverse_func = pquat_inv_via_phi
        inverse_name_recomputations = "pquat_inv_via_phi"
        # A failed first inversion must not silently change the requested strategy.
        core_inv = pquat_inv_via_phi(core_matrix, allow_pinv=False)
    first_inverse_duration = time.perf_counter() - first_inverse_start

    if verbose:
        print(f"First inverse took {first_inverse_duration}")

    # Counters for info
    row_swaps = 0
    col_swaps = 0
    sweeps = 0
    history = []
    if prof is not None:
        prof.inc(inverse_name_recomputations, 1)  # initial pinv
        prof.inc("rank1_row_failures", 0)
        prof.inc("rank1_col_failures", 0)
        prof.inc("rank1_row_success", 0)
        prof.inc("rank1_col_success", 0)

    if track_history:
        history.append((row_indices.copy(), col_indices.copy(), core_matrix.copy()))

    for _ in range(max_sweeps):
        sweep_changed = False

        # Row phase
        while True:
            # C = A[:, J] @ B^{-1}
            coeff_matrix = pmatmat(matrix[:, col_indices], core_inv)

            p, q, max_coeff = p_find_best_candidate(
                coeff_matrix,
                forbidden_indices=row_indices,
                axis=0
            )

            if max_coeff <= 1.0 + tol:
                break

            # Accept swap
            row_indices[q] = p
            row_swaps += 1
            sweep_changed = True

            new_row = matrix[p, col_indices].copy()
            old_row = core_matrix[q, :].copy()
            core_matrix[q, :] = new_row

            if use_rank1_update:
                if prof is not None:
                    t0 = time.perf_counter()
                new_inv, success = _row_update_quat(core_inv, q, new_row, old_row, eps=rank1_update_eps)
                if prof is not None:
                    prof.add_time("rank1_row_update", time.perf_counter() - t0)

                if success:
                    core_inv = new_inv
                    if prof is not None:
                        prof.inc("rank1_row_success", 1)
                else:
                    core_inv = inverse_func(core_matrix)
                    if prof is not None:
                        prof.inc("rank1_row_failures", 1)
                        prof.inc(inverse_name_recomputations, 1)
            else:
                core_inv = inverse_func(core_matrix)
                if prof is not None:
                    prof.inc(inverse_name_recomputations, 1)

            if track_history:
                history.append((row_indices.copy(), col_indices.copy(), core_matrix.copy()))

        # Column phase
        while True:
            # C' = B^{-1} @ A[I, :]
            coeff_matrix = pmatmat(core_inv, matrix[row_indices, :])

            q, r, max_coeff = p_find_best_candidate(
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

            new_col = matrix[row_indices, r].reshape(k, 1).copy()
            old_col = core_matrix[:, q].reshape(k, 1).copy()
            core_matrix[:, q] = new_col.ravel()

            if use_rank1_update:
                if prof is not None:
                    t0 = time.perf_counter()
                new_inv, success = _col_update_quat(core_inv, q, new_col, old_col, eps=rank1_update_eps)
                if prof is not None:
                    prof.add_time("rank1_col_update", time.perf_counter() - t0)

                if success:
                    core_inv = new_inv
                    if prof is not None:
                        prof.inc("rank1_col_success", 1)
                else:
                    core_inv = inverse_func(core_matrix)
                    if prof is not None:
                        prof.inc("rank1_col_failures", 1)
                        prof.inc(inverse_name_recomputations, 1)
            else:
                core_inv = inverse_func(core_matrix)
                if prof is not None:
                    prof.inc(inverse_name_recomputations, 1)

        if track_history:
            history.append((row_indices.copy(), col_indices.copy(), core_matrix.copy()))

        sweeps += 1
        if not sweep_changed:
            break

    info = {
        "initialization": initialization,
        "row_swaps": row_swaps,
        "col_swaps": col_swaps,
        "iterations": row_swaps + col_swaps,
        "sweeps": sweeps,
        "elapsed_time": time.perf_counter() - execution_start,
        "history": history if track_history else None,
    }

    if prof is not None:
        info["profiling"] = prof.summary()

    return row_indices, col_indices, core_matrix, info
