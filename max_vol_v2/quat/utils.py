from quatica.solver import NewtonSchulzPseudoinverse
from quatica.utils import real_expand, real_contract, quat_frobenius_norm
import numpy as np
from numpy.linalg import inv, pinv
from quaternion import quaternion, as_quat_array, as_float_array
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List, Dict, Union, Any


def quat_safe_pinv(A, max_iter=100, tol=1e-12):
    solver = NewtonSchulzPseudoinverse(
        max_iter=max_iter,
        tol=tol,
        verbose=False,
    )
    X, _, _ = solver.compute(A)
    return X


def _quat_to_complex_blocks(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Q (k, k) over H -> (A,B) in C^{k, k} such that Q = A + B*j,
    where for q=a+bi+cj+dk:  A = a+bi,  B = c+di.
    """
    f = as_float_array(Q)  # (...,4) with [a,b,c,d]
    a, b, c, d = f[..., 0], f[..., 1], f[..., 2], f[..., 3]
    A = a + 1j * b
    B = c + 1j * d
    return A, B


def _complex_blocks_to_quat(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Inverse of Q = A + B*j  (A,B complex) back to quaternion entries:
    A=a+bi, B=c+di  =>  q = a + b i + c j + d k.
    """
    a = np.real(A)
    b = np.imag(A)
    c = np.real(B)
    d = np.imag(B)
    return as_quat_array(np.stack([a, b, c, d], axis=-1))


def quat_phi_square(Q: np.ndarray) -> np.ndarray:
    """
    Standard complex embedding Φ(Q) = [[A, B], [-conj(B), conj(A)]]
    where Q = A + B*j.
    """
    A, B = _quat_to_complex_blocks(Q)
    top = np.hstack([A, B])
    bot = np.hstack([-np.conjugate(B), np.conjugate(A)])
    return np.vstack([top, bot])


def quat_inv_via_phi(B: np.ndarray, rcond: float = 1e-12, *, allow_pinv: bool = True) -> np.ndarray:
    """
    Invert B using its complex embedding. Set allow_pinv=False to propagate
    a failed inversion instead of falling back to the pseudoinverse.
    """
    if B.shape[0] != B.shape[1]:
        raise ValueError("quat_inv_via_phi expects a square matrix")

    PhiB = quat_phi_square(B)

    try:
        PhiBinv = inv(PhiB)
    except np.linalg.LinAlgError:
        if not allow_pinv:
            raise
        PhiBinv = pinv(PhiB)

    k = B.shape[0]
    Ainv = PhiBinv[:k, :k]
    Binv = PhiBinv[:k, k:2 * k]
    return _complex_blocks_to_quat(Ainv, Binv)


class Profiler:
    def __init__(self):
        self.time: Dict[str, float] = {}
        self.calls: Dict[str, int] = {}
        self.counts: Dict[str, int] = {}

    def add_time(self, key: str, dt: float):
        self.time[key] = self.time.get(key, 0.0) + dt
        self.calls[key] = self.calls.get(key, 0) + 1

    def inc(self, key: str, n: int = 1):
        self.counts[key] = self.counts.get(key, 0) + n

    def summary(self) -> Dict[str, Any]:
        # average time per call where applicable
        avg = {}
        for k, t in self.time.items():
            c = self.calls.get(k, 0)
            avg[k + "_avg"] = (t / c) if c else None
        return {
            "time_seconds": dict(self.time),
            "calls": dict(self.calls),
            "counts": dict(self.counts),
            "avg_seconds_per_call": avg,
        }


def plot_profile(
        profiling: Dict[str, Any],
        title: str = "",
        top_n: Optional[int] = None,
        include_zero: bool = False,
        normalize: bool = False,
        show: bool = True,
) -> Tuple[plt.Figure, List[plt.Axes]]:
    if "time_seconds" not in profiling:
        raise ValueError("profiling must contain 'time_seconds'")

    time_sec: Dict[str, float] = profiling["time_seconds"]
    avg_sec: Dict[str, float] = profiling.get("avg_seconds_per_call", {}) or {}
    calls: Dict[str, int] = profiling.get("calls", {}) or {}

    items: List[Tuple[str, float]] = []
    for k, v in time_sec.items():
        if v is None:
            continue
        v = float(v)
        if not include_zero and v <= 0:
            continue
        items.append((k, v))

    if not items:
        raise ValueError("No timing entries found to plot.")

    items.sort(key=lambda kv: kv[1], reverse=True)

    if top_n is not None:
        items = items[:top_n]

    labels = []
    total_vals = []
    avg_vals = []

    for k, total in items:
        c = calls.get(k, 0)
        if c:
            labels.append(f"{k}\n(calls={c})")
        else:
            labels.append(k)

        total_vals.append(total)

        avg_key = k + "_avg"
        avg_vals.append(avg_sec.get(avg_key, 0.0))

    if normalize:
        s = sum(total_vals)
        if s <= 0:
            s = 1.0
        total_vals = [100.0 * v / s for v in total_vals]
        total_xlabel = "Total time (%)"
    else:
        total_xlabel = "Total time (s)"

    has_avg = any(v > 0 for v in avg_vals)

    if has_avg:
        fig, axes = plt.subplots(1, 2, figsize=(14, max(3.5, 0.45 * len(labels))))
        ax_total, ax_avg = axes
    else:
        fig, ax_total = plt.subplots(figsize=(10, max(3.5, 0.45 * len(labels))))
        axes = [ax_total]
        ax_avg = None

    y = list(range(len(labels)))

    ax_total.barh(y, total_vals)
    ax_total.set_yticks(y)
    ax_total.set_yticklabels(labels)
    ax_total.invert_yaxis()
    ax_total.set_xlabel(total_xlabel)
    ax_total.set_title("Total CPU time")

    for yi, v in zip(y, total_vals):
        ax_total.text(v, yi, f" {v:.3g}", va="center")

    if has_avg and ax_avg is not None:
        ax_avg.barh(y, avg_vals)
        ax_avg.set_yticks(y)
        ax_avg.set_yticklabels([])
        ax_avg.invert_yaxis()
        ax_avg.set_xlabel("Avg time per call (s)")
        ax_avg.set_title("Average per call")

        for yi, v in zip(y, avg_vals):
            if v > 0:
                ax_avg.text(v, yi, f" {v:.3g}", va="center")

    fig.suptitle(title)
    fig.tight_layout()

    if show:
        plt.show()

    return fig, axes


_Q0 = quaternion(0, 0, 0, 0)
_Q1 = quaternion(1, 0, 0, 0)

def _col_norm2_from(A: np.ndarray, j: int, k0: int) -> float:
    """Squared Frobenius/2-norm of quaternion column j from row k0 (real scalar)."""
    # A[k0:, j:j+1] is a (rows, 1) quaternion matrix -> Frobenius is sqrt(sum |.|^2)
    nrm = quat_frobenius_norm(A[k0:, j:j+1])
    return float(nrm * nrm)

def _householder_vec_quat(x: np.ndarray):
    """
    Quaternion Householder vector v and real beta.
    Reflector: H = I - beta v v*  (beta real)
    such that H x = [alpha, 0, ..., 0]^T
    """
    # squared norm (real)
    sigma = float(np.sum(np.abs(x) ** 2))
    if sigma == 0.0:
        v = x.copy()
        beta = 0.0
        alpha = _Q0
        return v, beta, alpha

    x0 = x[0]
    x0_abs = float(abs(x0))
    normx = np.sqrt(sigma)

    # unit quaternion u aligned with x0, else 1
    if x0_abs > 0.0:
        u = x0 / x0_abs
    else:
        u = _Q1

    alpha = -u * normx

    v = x.copy()
    v[0] = v[0] - alpha

    vv = float(np.sum(np.abs(v) ** 2))
    beta = 0.0 if vv == 0.0 else (2.0 / vv)
    return v, beta, alpha

def _apply_reflector_left(A_sub: np.ndarray, v: np.ndarray, beta: float):
    """
    Apply H = I - beta v v* from the left:
        A_sub <- A_sub - beta v (v* A_sub)
    where v* is conjugate transpose.
    """
    if beta == 0.0:
        return A_sub
    # w = v* A_sub  (1×cols)
    w = (np.conjugate(v)[:, None] * A_sub).sum(axis=0)  # shape (cols,)
    return A_sub - (beta * v[:, None]) * w[None, :]

def _build_thin_Q_from_reflectors(m: int, K: int, Vs, betas, ks, dtype):
    """
    Build Q of shape (m, K) by applying stored reflectors to first K columns of I.
    """
    Q = np.zeros((m, K), dtype=dtype)
    for i in range(K):
        Q[i, i] = _Q1

    for idx in range(len(ks) - 1, -1, -1):
        k = ks[idx]
        v = Vs[idx]
        beta = betas[idx]
        if beta == 0.0:
            continue
        Q[k:, :] = _apply_reflector_left(Q[k:, :], v, beta)

    return Q

def qr_qua_pivot(X_quat: np.ndarray, rank=None, compute_q=True):
    """
    Quaternion QR decomposition with column pivoting (Householder).

    Matches quatica's qr_qua output SHAPES:
      - if m >= n: Q (m×n), R (n×n)
      - if m <  n: Q (m×m), R (m×n)

    Additionally returns piv such that:
        X_quat[:, piv] = Q @ R

    Returns:
    --------
    (Q_quat, R_quat, piv)
    """
    if not (isinstance(X_quat, np.ndarray) and X_quat.dtype == np.quaternion):
        raise ValueError("X_quat must be a numpy.ndarray with dtype=np.quaternion")

    A = X_quat.copy()
    m, n = A.shape
    Kfull = min(m, n)
    K = Kfull if rank is None else min(rank, Kfull)

    piv = list(range(n))

    # initial column norms (squared)
    col_norms = np.array([_col_norm2_from(A, j, 0) for j in range(n)], dtype=float)
    col_norms_orig = col_norms.copy()

    Vs, betas, ks = [], [], []

    for k in range(K):
        # --- pick pivot among quaternion columns k..n-1 ---
        jmax = k + int(np.argmax(col_norms[k:]))
        if jmax != k:
            A[:, [k, jmax]] = A[:, [jmax, k]]
            col_norms[[k, jmax]] = col_norms[[jmax, k]]
            col_norms_orig[[k, jmax]] = col_norms_orig[[jmax, k]]
            piv[k], piv[jmax] = piv[jmax], piv[k]

        # --- Householder on A[k:, k] ---
        x = A[k:, k]
        v, beta, _alpha = _householder_vec_quat(x)

        # apply to trailing block
        A[k:, k:] = _apply_reflector_left(A[k:, k:], v, beta)

        # enforce exact triangular structure numerically
        if k + 1 < m:
            A[k+1:, k] = _Q0

        Vs.append(v)
        betas.append(beta)
        ks.append(k)

        # --- norm updates (with occasional recompute) ---
        for j in range(k+1, n):
            aj = A[k, j]
            col_norms[j] = max(0.0, col_norms[j] - float(abs(aj) ** 2))

        # recompute if estimate got too stale
        for j in range(k+1, n):
            if col_norms[j] <= 0.001 * col_norms_orig[j]:
                col_norms[j] = _col_norm2_from(A, j, k+1)
                col_norms_orig[j] = col_norms[j]

    if m >= n:
        # Thin QR: Q (m×n), R (n×n)
        R_quat = A[:n, :n].copy()
        if compute_q:
            Q_quat = _build_thin_Q_from_reflectors(m, n, Vs, betas, ks, dtype=X_quat.dtype)
        else:
            Q_quat = None
    else:
        # Wide: Full Q (m×m), R (m×n)
        R_quat = A[:m, :].copy()
        if compute_q:
            Q_quat = _build_thin_Q_from_reflectors(m, m, Vs, betas, ks, dtype=X_quat.dtype)
        else:
            Q_quat = None

    return Q_quat, R_quat, piv
