import numpy as np
from scipy.linalg import qr, svd
from .utils import safe_inv
from typing import Optional, Tuple, List, Dict, Union, Any


def _maxvol_rows(
        matrix: np.ndarray,
        k: int,
        tol: float = 0.01,
        max_swaps: int = 1000
) -> Tuple[List[int], List[int], np.ndarray]:
    """
    One-sided MaxVol (row selection)

     Parameters:
        matrix: input matrix A (m, n)
        k: target core size (k <= min(m, n))
        tol: stopping criteria
        max_swaps: maximum row swaps amount

    Returns:
        - selected row indices (I)
        - selected column indices (J)
        - final core B=A[I, J]
    """

    _, _, piv = qr(matrix, pivoting=True)
    row_indices = piv[:k].tolist()
    col_indices = list(range(k))
    core_matrix = matrix[row_indices, :k].copy()

    swaps = 0
    while swaps < max_swaps:
        core_matrix_inv = safe_inv(core_matrix)

        B = matrix[:, :k] @ core_matrix_inv
        absB = np.abs(B)
        flat_idx = np.argmax(absB)
        i, j = divmod(flat_idx, k)

        if absB[i, j] <= 1.0 + tol:
            break

        row_indices[j] = i
        core_matrix = matrix[row_indices, :k]
        swaps += 1

    return row_indices, col_indices, core_matrix


def _select_block(block: np.ndarray, b: int, tol: float, max_swaps: int):
    """
    Select b row indices from given block using MaxVol

    Parameters:
        block : given block (matrix)
        b : block size
        tol : tolerance
        max_swaps: maximum row swaps amount

    Returns:
        - selected row indices (I)
    """
    m, r = block.shape
    I, _, _ = _maxvol_rows(block, min(b, r), tol, max_swaps)
    return I


def adaptive_block_deim(
        matrix: np.ndarray,
        k: int,
        b: int,
        rho: float = 0.95,
        tol: float = 0.01,
        max_swaps: int = 1000,
) -> Tuple[List[int], List[int], np.ndarray, Dict[str, Any]]:
    """
    Adaptive Block DEIM Algorithm

    Parameters:
        matrix : input matrix (m, n)
        k : target core size (k <= min(m, n))
        b : maximal block size
        rho : adaptivity threshold (default 0.95)
        tol : MaxVol tolerance
        max_swaps: maximum row swaps per MaxVol call

    Returns:
        - selected row indices (I)
        - selected column indices (J)
        - final core B=A[I, J]
        - dict with info with keys {"maxvol_calls"}
    """

    U, _, Vt = svd(matrix, full_matrices=False)
    V = Vt.T

    U = U[:, :k].copy()
    V = V[:, :k].copy()

    s = []
    p = []

    maxvol_calls = 0

    # row indices (U)
    j = 0
    while j < k:
        # Orthogonalization
        if j > 0:
            A = U[s, :j]
            rhs = U[s, j]
            try:
                u_tilde = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                u_tilde = np.linalg.pinv(A) @ rhs
            U[:, j] -= U[:, :j] @ u_tilde

        # Chck two largest values to decide adaptivity
        col = np.abs(U[:, j])
        ind_sorted = np.argsort(-col)

        u1 = col[ind_sorted[0]]
        ind1 = ind_sorted[0]
        u2 = col[ind_sorted[1]] if len(ind_sorted) > 1 else 0

        # Adaptivity decision
        if (j + b > k) or (u2 < rho * u1):
            s.append(ind1)
            j += 1
        else:
            cols_end = min(j + b, k)

            # Orthogonalize future block
            if j > 0:
                A = U[s, :j]
                B_block = U[s, j:cols_end]

                try:
                    X = np.linalg.solve(A, B_block)
                except np.linalg.LinAlgError:
                    X = np.linalg.pinv(A) @ B_block

                U[:, j:cols_end] -= U[:, :j] @ X

            # Block selection
            block_indices = _select_block(
                U[:, j:cols_end],
                cols_end - j,
                tol,
                max_swaps
            )
            maxvol_calls += 1

            s.extend(block_indices)
            j = cols_end

    # column indices (V)
    j = 0
    while j < k:
        # Orthogonalization
        if j > 0:
            A = V[p, :j]
            rhs = V[p, j]

            try:
                v_tilde = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                v_tilde = np.linalg.pinv(A) @ rhs

            V[:, j] -= V[:, :j] @ v_tilde

        col = np.abs(V[:, j])
        ind_sorted = np.argsort(-col)

        u1 = col[ind_sorted[0]]
        ind1 = ind_sorted[0]
        u2 = col[ind_sorted[1]] if len(ind_sorted) > 1 else 0

        if (j + b > k) or (u2 < rho * u1):
            p.append(ind1)
            j += 1
        else:
            cols_end = min(j + b, k)

            if j > 0:
                A = V[p, :j]
                B_block = V[p, j:cols_end]

                try:
                    X = np.linalg.solve(A, B_block)
                except np.linalg.LinAlgError:
                    X = np.linalg.pinv(A) @ B_block

                V[:, j:cols_end] -= V[:, :j] @ X

            block_indices = _select_block(
                V[:, j:cols_end],
                cols_end - j,
                tol,
                max_swaps
            )
            maxvol_calls += 1

            p.extend(block_indices)
            j = cols_end

    I = s
    J = p
    B = matrix[np.ix_(s, p)].copy()

    info = {
        "maxvol_calls": maxvol_calls,
    }

    return I, J, B, info
