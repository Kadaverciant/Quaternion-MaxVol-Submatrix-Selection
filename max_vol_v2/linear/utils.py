import numpy as np
from numpy.linalg import inv, pinv


def safe_inv(matrix: np.ndarray) -> np.ndarray:
    """
    Safe inverse matrix with pseudo-inverse if error is faced.

    Parameters:
        matrix: input matrix

    Returns:
        inverse of matrix
    """
    try:
        return inv(matrix)
    except np.linalg.LinAlgError:
        return pinv(matrix)
