import time
import numpy as np
import quaternion
from scipy.linalg import qr
from quatica.utils import quat_matmat, quat_frobenius_norm
from quatica.decomp.qsvd import classical_qsvd
from .utils import quat_safe_pinv, quat_inv_via_phi, qr_qua_pivot
from typing import Optional, Tuple, List, Dict, Union, Any, Literal


def _maxvol_rows(
        matrix: np.ndarray,
        k: int,
        tol: float = 0.01,
        max_swaps: int = 1000,
        inverse_strategy: Literal["Phi", "pinv"] = "Phi",
        init_strategy: Literal["norm", "qr"] = "qr",
        pinv_max_iter: int = 100,
) -> Tuple[List[int], List[int], np.ndarray]:
    """
    One-sided MaxVol (row selection)

     Parameters:
        matrix: input matrix A (m, n)
        k: target core size (k <= min(m, n))
        tol: stopping criteria
        max_swaps: maximum row swaps amount
        inverse_strategy: if pinv, uses Newton-Schulz Pseudoinverse to update core matrix. If Phi - converts it in C^{2m, 2n} matrix and calculate inverse via np.linalg.inv
        init_strategy: how to choose initial rows/columns (via norms or pivots from qr decomposition)
        pinv_max_iter: max amount of iterations for Newton-Schulz Pseudoinverse solver

    Returns:
        - selected row indices (I)
        - selected column indices (J)
        - final core B=A[I, J]
    """
    m, b = matrix.shape
    if k <= 0 or k > min(m, b):
        raise ValueError(f"k must be in 1..{min(m, b)} (matrix is {m}, {b})")

    # Since core size equal to one of block dims
    col_indices = list(range(k))

    row_indices = list(range(k))

    if init_strategy == "norm":
        row_scores = [
            (i, float(quat_frobenius_norm(matrix[i:i + 1, col_indices])))
            for i in range(m)
        ]
        row_scores.sort(key=lambda t: t[1], reverse=True)
        row_indices = [i for i, _ in row_scores[:k]]
    
    if init_strategy == "qr":
        _, _, row_pivots = qr_qua_pivot(matrix.T, rank=k, compute_q=False)

        row_indices = list(map(int, row_pivots[:k]))

    core_matrix = matrix[np.ix_(row_indices, col_indices)]

    def inverse_func(A: np.ndarray) -> np.ndarray:
        if inverse_strategy == "pinv":
            return quat_safe_pinv(A, max_iter=pinv_max_iter)
        else:
            return quat_inv_via_phi(A)

    swaps = 0
    while swaps < max_swaps:
        core_matrix_inv = inverse_func(core_matrix)

        C = quat_matmat(matrix[:, :k], core_matrix_inv)
        absC = np.abs(C)
        mask = np.ones_like(absC, dtype=bool)
        mask[row_indices, :] = False
        if not np.any(mask):
            break

        flat_idx = int(np.argmax(np.where(mask, absC, -np.inf)))
        i, j = divmod(flat_idx, k)

        if absC[i, j] <= 1.0 + tol:
            break

        row_indices[j] = i
        core_matrix = matrix[np.ix_(row_indices, col_indices)]
        swaps += 1

    return row_indices, col_indices, core_matrix, swaps


def _select_block(
        block: np.ndarray, 
        b: int, 
        tol: float, 
        max_swaps: int,
        inverse_strategy: Literal["Phi", "pinv"] = "Phi",
        init_strategy: Literal["norm", "qr"] = "qr",
        pinv_max_iter: int = 100,
):
    """
    Select b row indices from given block using MaxVol

    Parameters:
        block : given block (matrix)
        b : block size
        tol : tolerance
        max_swaps: maximum row swaps amount
        inverse_strategy: if pinv, uses Newton-Schulz Pseudoinverse to update core matrix. If Phi - converts it in C^{2m, 2n} matrix and calculate inverse via np.linalg.inv
        init_strategy: how to choose initial rows/columns (via norms or pivots from qr decomposition)
        pinv_max_iter: max amount of iterations for Newton-Schulz Pseudoinverse solver


    Returns:
        - selected row indices (I)
    """
    m, r = block.shape
    #
    I, _, _, swaps = _maxvol_rows(block, min(b, r), tol, max_swaps=max_swaps, inverse_strategy=inverse_strategy, pinv_max_iter=pinv_max_iter, init_strategy=init_strategy)
    return I, swaps


def adaptive_block_deim(
        matrix: quaternion,
        k: int,
        b: int,
        rho: float = 0.95,
        tol: float = 0.01,
        max_swaps: int = 1000,
        inverse_strategy: Literal["Phi", "pinv"] = "Phi",
        init_strategy: Literal["norm", "qr"] = "qr",
        pinv_max_iter: int = 100,
        verbose: bool = False,
) -> Tuple[List[int], List[int], np.ndarray, Dict[str, Any]]:
    """
    Adaptive Quaternion Block-DEIM Algorithm with MaxVol.

    Parameters:
        matrix : input matrix (m, n)
        k : target core size (k <= min(m, n))
        b : maximal block size
        rho : adaptivity threshold (default 0.95)
        tol : MaxVol tolerance
        max_swaps: maximum row swaps per MaxVol call
        inverse_strategy: MaxVol part inverse strategy (default "Phi")
        init_strategy: how to choose initial rows/columns in MaxVol part (via norms or pivots from qr decomposition)
        pinv_max_iter: max amount of iterations for Newton-Schulz Pseudoinverse solver

    Returns:
        - selected row indices (I)
        - selected column indices (J)
        - final core B=A[I, J]
        - dict with info with keys {"maxvol_calls","row_loops","col_loops","iterations","elapsed_time"}
    """
    execution_start = time.perf_counter()

    if verbose:
        print("Start initialization")
    U, _, V = classical_qsvd(matrix, k)
    if verbose:
        print(f"Initialized within {time.perf_counter() - execution_start}")

    s = np.zeros(k, dtype=int)
    p = np.zeros(k, dtype=int)

    maxvol_calls = 0

    row_phase_start = time.perf_counter()
    if verbose:
        print("Start row phase")

    # row indices (U)
    row_loops = 0
    j = 0
    maxvol_swaps = 0
    adaptive_steps = 0
    while j < k:
        row_loops += 1
        # Orthogonalization
        if j > 0:
            A = U[s[:j], :j]
            rhs = U[s[:j], j:j + 1]

            # Solve sistem via pseudoinverse AX=B => X = A^{dag}B
            A_pinv = quat_safe_pinv(A, max_iter=pinv_max_iter)
            u_tilde = quat_matmat(A_pinv, rhs)

            U[:, j:j + 1] -= quat_matmat(U[:, :j], u_tilde)

        # Chck two largest values to decide adaptivity
        col = np.abs(U[:, j])
        ind_sorted = np.argsort(-col)

        u1 = col[ind_sorted[0]]
        ind1 = ind_sorted[0]
        u2 = col[ind_sorted[1]] if len(ind_sorted) > 1 else 0

        # Adaptivity decision
        if (j + b > k) or (u2 < rho * u1):
            s[j] = ind1
            j += 1
            adaptive_steps += 1
        else:
            cols_end = min(j + b, k)

            # Orthogonalize future block
            if j > 0:
                A = U[s[:j], :j]
                B_block = U[s[:j], j:cols_end]

                A_pinv = quat_safe_pinv(A, max_iter=pinv_max_iter)
                X = quat_matmat(A_pinv, B_block)

                U[:, j:cols_end] -= quat_matmat(U[:, :j], X)

            # Block selection
            block_indices, swaps = _select_block(
                U[:, j:cols_end],
                cols_end - j,
                tol=tol,
                max_swaps=max_swaps,
                inverse_strategy=inverse_strategy,
                init_strategy=init_strategy,
                pinv_max_iter=pinv_max_iter,
            )
            maxvol_calls += 1
            maxvol_swaps += swaps

            s[j:cols_end] = block_indices
            j = cols_end

    if verbose:
        print(f"Row phase finished within {time.perf_counter() - row_phase_start}")

    col_phase_start = time.perf_counter()
    if verbose:
        print("Start col phase")

    # column indices (V)
    col_loops = 0
    j = 0
    while j < k:
        col_loops += 1
        # Orthogonalization
        if j > 0:
            A = V[p[:j], :j]
            rhs = V[p[:j], j:j + 1]

            A_pinv = quat_safe_pinv(A, max_iter=pinv_max_iter)
            v_tilde = quat_matmat(A_pinv, rhs)

            V[:, j:j + 1] -= quat_matmat(V[:, :j], v_tilde)

        col = np.abs(V[:, j])
        ind_sorted = np.argsort(-col)

        u1 = col[ind_sorted[0]]
        ind1 = ind_sorted[0]
        u2 = col[ind_sorted[1]] if len(ind_sorted) > 1 else 0

        if (j + b > k) or (u2 < rho * u1):
            p[j] = ind1
            j += 1
            adaptive_steps += 1
        else:
            cols_end = min(j + b, k)

            if j > 0:
                A = V[p[:j], :j]
                B_block = V[p[:j], j:cols_end]

                A_pinv = quat_safe_pinv(A, max_iter=pinv_max_iter)
                X = quat_matmat(A_pinv, B_block)

                V[:, j:cols_end] -= quat_matmat(V[:, :j], X)

            block_indices, swaps = _select_block(
                V[:, j:cols_end],
                cols_end - j,
                tol=tol,
                max_swaps=max_swaps,
                inverse_strategy=inverse_strategy,
                init_strategy=init_strategy,
                pinv_max_iter=pinv_max_iter,
            )
            maxvol_calls += 1
            maxvol_swaps += swaps

            p[j:cols_end] = block_indices
            j = cols_end
    
    if verbose:
        print(f"Col phase finished within {time.perf_counter() - col_phase_start}")

    I = s.tolist()
    J = p.tolist()
    B = matrix[np.ix_(s, p)].copy()

    info = {
        "maxvol_calls": maxvol_calls,
        "maxvol_swaps": maxvol_swaps,
        "row_loops": row_loops,
        "col_loops": col_loops,
        "adaptive_steps": adaptive_steps,
        "iterations": row_loops + col_loops,
        "elapsed_time": time.perf_counter() - execution_start,
    }

    return I, J, B, info
