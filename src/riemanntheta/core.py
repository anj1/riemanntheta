"""
Fast pointwise evaluation of the Riemann theta function.

Implements the Deconinck-Heil-Bobenko-van Hoeij-Schmies pointwise
truncation: factor the exponential growth, choose an ellipsoid radius from the
incomplete-gamma tail estimate, and enumerate the integer points in the shifted
ellipsoid.

This version fixes the main performance bug in the first implementation:
ellipsoid enumeration is now done Fincke-Pohst style directly against the rows
of the Cholesky factor, and theta terms are evaluated in vectorized batches
instead of materializing all lattice points as Python tuples.

Dependencies: numpy, scipy.  No SageMath.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterator, Literal, Optional

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq
from scipy.special import gammaincc, gammaln

try:
    from numba import njit as _numba_njit
    _NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - optional acceleration
    _numba_njit = None
    _NUMBA_AVAILABLE = False

ErrorMode = Literal["rigorous", "fill"]


@dataclass(frozen=True)
class ThetaInfo:
    """Diagnostics returned when ``return_info=True``."""

    genus: int
    epsilon: float
    error_mode: ErrorMode
    rho: float
    radius_R: float
    radius_lattice: float
    terms: int
    growth_exponent: float
    scaled_error_bound: float
    center: np.ndarray
    shift: np.ndarray
    frac_shift: np.ndarray


def _as_complex_vector(z: ArrayLike) -> np.ndarray:
    z = np.asarray(z, dtype=np.complex128)
    if z.ndim != 1:
        raise ValueError("z must be a one-dimensional complex vector")
    return z


def _as_complex_matrix(Omega: ArrayLike, g: int) -> np.ndarray:
    Omega = np.asarray(Omega, dtype=np.complex128)
    if Omega.shape != (g, g):
        raise ValueError(f"Omega must have shape {(g, g)}, got {Omega.shape}")
    if not np.allclose(Omega, Omega.T, rtol=1e-11, atol=1e-12):
        raise ValueError("Omega must be symmetric")
    return Omega


def _validate_riemann_matrix(Omega: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.real(Omega).astype(float)
    Y = np.imag(Omega).astype(float)
    Y = 0.5 * (Y + Y.T)
    try:
        L = np.linalg.cholesky(Y)  # Y = L L^T
    except np.linalg.LinAlgError as exc:
        raise ValueError("imaginary part of Omega must be positive definite") from exc
    T = L.T  # paper convention: Y = T^T T, T upper triangular
    return X, Y, T


def _nearest_integer(q: np.ndarray) -> np.ndarray:
    """Component-wise nearest integer. Half-integers are rounded upward."""
    return np.floor(q + 0.5).astype(np.int64)


def _range_for_row(mid: float, half_width: float) -> tuple[int, int]:
    # The tiny padding prevents missing boundary points through floating error.
    pad = 32.0 * np.finfo(float).eps * max(1.0, abs(mid), abs(half_width))
    return math.ceil(mid - half_width - pad), math.floor(mid + half_width + pad)


def _iter_ellipsoid_cholesky(
    T: np.ndarray,
    center: np.ndarray,
    radius: float,
    *,
    strict: bool = True,
    max_points: Optional[int] = None,
) -> Iterator[np.ndarray]:
    """Yield all n in Z^g satisfying ||T @ (n - center)|| < radius.

    T must be upper triangular with positive diagonal.  Enumeration proceeds
    from the last coordinate to the first.  For fixed suffix n[k+1:], the kth
    Cholesky row gives an exact interval for n[k], so no triangular solve is
    done inside the recursion.
    """
    T = np.asarray(T, dtype=float)
    center = np.asarray(center, dtype=float)
    g = center.size
    if T.shape != (g, g):
        raise ValueError("dimension mismatch in ellipsoid enumeration")
    if radius < 0.0:
        return

    r2 = float(radius * radius)
    tol = 128.0 * np.finfo(float).eps * max(1.0, r2)
    delta = np.zeros(g, dtype=float)
    nvec = np.zeros(g, dtype=np.int64)
    count = 0

    def admissible(d2: float) -> bool:
        # Using a tolerance here is intentional: the mathematical truncation is
        # open, but a point exactly on the boundary is numerically ambiguous and
        # including it is harmless for accuracy.
        return d2 < r2 + tol if strict else d2 <= r2 + tol

    def rec(k: int, dist2_suffix: float):
        nonlocal count
        if k < 0:
            count += 1
            if max_points is not None and count > max_points:
                raise RuntimeError(f"ellipsoid enumeration exceeded max_points={max_points}")
            yield nvec.copy()
            return

        remaining = r2 - dist2_suffix
        if remaining < -tol:
            return
        remaining = max(0.0, remaining)
        tkk = float(T[k, k])
        if tkk <= 0.0:
            raise ValueError("T must have positive diagonal")

        # Row contribution: T[k,k]*(n[k]-center[k]) + sum_{j>k} T[k,j]*(n[j]-center[j]).
        row_suffix = float(T[k, k + 1 :] @ delta[k + 1 :]) if k + 1 < g else 0.0
        mid = float(center[k] - row_suffix / tkk)
        half_width = math.sqrt(remaining) / tkk
        lo, hi = _range_for_row(mid, half_width)

        for nk in range(lo, hi + 1):
            dk = float(nk) - float(center[k])
            row_value = tkk * dk + row_suffix
            new_dist2 = dist2_suffix + row_value * row_value
            if not admissible(new_dist2):
                continue
            nvec[k] = nk
            delta[k] = dk
            yield from rec(k - 1, new_dist2)

    yield from rec(g - 1, 0.0)


def _enumerate_ellipsoid(
    T: np.ndarray,
    center: ArrayLike,
    radius: float,
    *,
    strict: bool = True,
    max_points: Optional[int] = None,
) -> np.ndarray:
    """Return all n in Z^g with ||T @ (n - center)|| < radius."""
    center = np.asarray(center, dtype=float)
    pts = list(_iter_ellipsoid_cholesky(T, center, radius, strict=strict, max_points=max_points))
    if not pts:
        return np.empty((0, center.size), dtype=np.int64)
    return np.asarray(pts, dtype=np.int64)


def _shortest_lattice_length(T: np.ndarray, *, max_points: Optional[int] = None) -> float:
    """Exact shortest nonzero length min_{n != 0} ||T n||.

    This uses the same row-recursive enumeration, with the shortest coordinate
    vector length as the initial radius.  For very hard high-dimensional bases,
    pass max_points to fail instead of running indefinitely.
    """
    Y = T.T @ T
    diag = np.diag(Y)
    if np.any(diag <= 0):
        raise ValueError("invalid lattice basis")
    radius = math.sqrt(float(np.min(diag))) * (1.0 + 1e-12)
    pts = _enumerate_ellipsoid(
        T,
        np.zeros(T.shape[0]),
        radius,
        strict=False,
        max_points=max_points,
    )
    best_sq = math.inf
    for n in pts:
        if np.all(n == 0):
            continue
        v = T @ n.astype(float)
        sq = float(v @ v)
        if sq < best_sq:
            best_sq = sq
    if not math.isfinite(best_sq):
        raise RuntimeError("failed to find a nonzero lattice vector")
    return math.sqrt(best_sq)


def _scaled_error_bound_log(g: int, rho: float, R: float, Y: np.ndarray, mode: ErrorMode) -> float:
    a = 0.5 * g
    x = (R - 0.5 * rho) ** 2
    if x < 0.0:
        return math.inf
    q = float(gammaincc(a, x))  # regularized upper incomplete gamma Q(a, x)
    if q <= 0.0:
        return -math.inf
    if mode == "rigorous":
        # g*2^(g-1)/rho^g * Gamma(a, x)
        return math.log(g) + (g - 1) * math.log(2.0) - g * math.log(rho) + gammaln(a) + math.log(q)
    if mode == "fill":
        # Q(a, x) / sqrt(det(Y)) because |sqrt(pi)T| = pi^(g/2)*sqrt(det(Y)).
        sign, logdet = np.linalg.slogdet(Y)
        if sign <= 0:
            raise ValueError("Y must be positive definite")
        return math.log(q) - 0.5 * float(logdet)
    raise ValueError("error_mode must be 'rigorous' or 'fill'")


def _scaled_error_bound(g: int, rho: float, R: float, Y: np.ndarray, mode: ErrorMode) -> float:
    lb = _scaled_error_bound_log(g, rho, R, Y, mode)
    if lb == -math.inf:
        return 0.0
    if lb > 709.0:
        return math.inf
    return math.exp(lb)


def _solve_radius(g: int, rho: float, eps: float, Y: np.ndarray, mode: ErrorMode) -> tuple[float, float]:
    if not (eps > 0.0 and math.isfinite(eps)):
        raise ValueError("epsilon must be finite and positive")
    Rmin = 0.5 * (math.sqrt(2.0 * g) + rho)
    log_eps = math.log(eps)
    log_at_min = _scaled_error_bound_log(g, rho, Rmin, Y, mode)
    if log_at_min <= log_eps:
        return Rmin, _scaled_error_bound(g, rho, Rmin, Y, mode)

    def f(R: float) -> float:
        return _scaled_error_bound_log(g, rho, R, Y, mode) - log_eps

    lo = Rmin
    hi = max(Rmin + 1.0, 0.5 * rho + math.sqrt(max(1.0, -log_eps + g)))
    while f(hi) > 0.0:
        hi = 0.5 * rho + 2.0 * (hi - 0.5 * rho)
        if hi > 1e8:
            raise RuntimeError("could not bracket theta truncation radius")
    R = brentq(f, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=100)
    return float(R), _scaled_error_bound(g, rho, R, Y, mode)


def _sum_theta_over_ellipsoid(
    *,
    T: np.ndarray,
    X: np.ndarray,
    x: np.ndarray,
    center: np.ndarray,
    shift: np.ndarray,
    frac: np.ndarray,
    radius: float,
    batch_size: int,
    max_terms: Optional[int],
) -> tuple[complex, int]:
    """Enumerate the ellipsoid and sum theta terms in vectorized batches."""
    g = center.size
    r2 = float(radius * radius)
    tol = 128.0 * np.finfo(float).eps * max(1.0, r2)

    delta = np.zeros(g, dtype=float)
    nvec = np.zeros(g, dtype=np.int64)
    buf = np.empty((max(1, int(batch_size)), g), dtype=np.float64)
    pos = 0
    count = 0
    total = 0.0 + 0.0j
    shift_f = shift.astype(np.float64, copy=False)
    frac_f = frac.astype(np.float64, copy=False)
    Tt = T.T

    def flush() -> None:
        nonlocal pos, total
        if pos == 0:
            return
        n = buf[:pos]
        m = n - shift_f
        Xm = m @ X
        phase_real = 0.5 * np.einsum("ij,ij->i", Xm, m, optimize=True) + (m @ x)
        d = n + frac_f
        Td = d @ Tt
        damp = np.exp(-math.pi * np.einsum("ij,ij->i", Td, Td, optimize=True))
        total += complex(np.sum(damp * np.exp((2j * math.pi) * phase_real), dtype=np.complex128))
        pos = 0

    def add_point() -> None:
        nonlocal pos, count
        count += 1
        if max_terms is not None and count > max_terms:
            raise RuntimeError(f"ellipsoid enumeration exceeded max_terms={max_terms}")
        buf[pos, :] = nvec
        pos += 1
        if pos == buf.shape[0]:
            flush()

    def rec(k: int, dist2_suffix: float) -> None:
        if k < 0:
            add_point()
            return
        remaining = r2 - dist2_suffix
        if remaining < -tol:
            return
        remaining = max(0.0, remaining)
        tkk = float(T[k, k])
        if tkk <= 0.0:
            raise ValueError("T must have positive diagonal")
        row_suffix = float(T[k, k + 1 :] @ delta[k + 1 :]) if k + 1 < g else 0.0
        mid = float(center[k] - row_suffix / tkk)
        half_width = math.sqrt(remaining) / tkk
        lo, hi = _range_for_row(mid, half_width)
        for nk in range(lo, hi + 1):
            dk = float(nk) - float(center[k])
            row_value = tkk * dk + row_suffix
            new_dist2 = dist2_suffix + row_value * row_value
            if new_dist2 < r2 + tol:
                nvec[k] = nk
                delta[k] = dk
                rec(k - 1, new_dist2)

    rec(g - 1, 0.0)
    flush()
    return total, count


if _NUMBA_AVAILABLE:  # pragma: no branch
    @_numba_njit(cache=True)
    def _theta_rec_numba(k, dist2_suffix, T, X, x, center, shift, r2, tol, delta, nvec, acc, count, max_terms):
        if count[1] != 0:
            return
        g = center.shape[0]
        if k < 0:
            count[0] += 1
            if max_terms >= 0 and count[0] > max_terms:
                count[1] = 1
                return
            quad = 0.0
            lin = 0.0
            for i in range(g):
                mi = float(nvec[i]) - shift[i]
                lin += mi * x[i]
                row = 0.0
                for j in range(g):
                    mj = float(nvec[j]) - shift[j]
                    row += X[i, j] * mj
                quad += mi * row
            phase = 0.5 * quad + lin
            angle = 2.0 * math.pi * phase
            damp = math.exp(-math.pi * dist2_suffix)
            acc[0] += damp * math.cos(angle)
            acc[1] += damp * math.sin(angle)
            return

        remaining = r2 - dist2_suffix
        if remaining < -tol:
            return
        if remaining < 0.0:
            remaining = 0.0
        tkk = T[k, k]
        if tkk <= 0.0:
            count[1] = 2
            return
        row_suffix = 0.0
        for j in range(k + 1, g):
            row_suffix += T[k, j] * delta[j]
        mid = center[k] - row_suffix / tkk
        half_width = math.sqrt(remaining) / tkk
        pad = 64.0 * np.finfo(np.float64).eps * max(1.0, abs(mid), abs(half_width))
        lo = math.ceil(mid - half_width - pad)
        hi = math.floor(mid + half_width + pad)
        for nk in range(lo, hi + 1):
            dk = float(nk) - center[k]
            row_value = tkk * dk + row_suffix
            new_dist2 = dist2_suffix + row_value * row_value
            if new_dist2 < r2 + tol:
                nvec[k] = nk
                delta[k] = dk
                _theta_rec_numba(k - 1, new_dist2, T, X, x, center, shift, r2, tol, delta, nvec, acc, count, max_terms)
                if count[1] != 0:
                    return

    @_numba_njit(cache=True)
    def _sum_theta_numba(T, X, x, center, shift, radius, max_terms):
        g = center.shape[0]
        r2 = radius * radius
        tol = 128.0 * np.finfo(np.float64).eps * max(1.0, r2)
        delta = np.zeros(g, dtype=np.float64)
        nvec = np.zeros(g, dtype=np.int64)
        acc = np.zeros(2, dtype=np.float64)
        # count[0] = accepted terms, count[1] = status: 0 ok, 1 max_terms, 2 invalid T
        count = np.zeros(2, dtype=np.int64)
        _theta_rec_numba(g - 1, 0.0, T, X, x, center, shift, r2, tol, delta, nvec, acc, count, max_terms)
        return acc[0], acc[1], count[0], count[1]
else:
    _sum_theta_numba = None


class RiemannThetaEvaluator:
    """Reusable evaluator for a fixed Riemann matrix Omega."""

    def __init__(
        self,
        Omega: ArrayLike,
        *,
        epsilon: float = 1e-12,
        error_mode: ErrorMode = "fill",
        max_svp_points: Optional[int] = None,
        batch_size: int = 65536,
        use_numba: Optional[bool] = None,
    ) -> None:
        dummy_g = np.asarray(Omega).shape[0]
        Omega = _as_complex_matrix(Omega, dummy_g)
        X, Y, T = _validate_riemann_matrix(Omega)
        if error_mode not in ("rigorous", "fill"):
            raise ValueError("error_mode must be 'rigorous' or 'fill'")
        self.Omega = Omega
        self.X = X
        self.Y = Y
        self.T = T
        self.g = Omega.shape[0]
        self.epsilon = float(epsilon)
        self.error_mode: ErrorMode = error_mode
        self.batch_size = int(batch_size)
        self.use_numba = (_NUMBA_AVAILABLE and self.g >= 10) if use_numba is None else bool(use_numba and _NUMBA_AVAILABLE)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")

        # The theta lattice is generated by sqrt(pi) T, so rho includes sqrt(pi).
        self.rho = math.sqrt(math.pi) * _shortest_lattice_length(T, max_points=max_svp_points)
        self.R, self.scaled_error_bound = _solve_radius(self.g, self.rho, self.epsilon, Y, error_mode)
        self.radius_lattice = self.R / math.sqrt(math.pi)

    def theta(
        self,
        z: ArrayLike,
        *,
        scaled: bool = False,
        return_info: bool = False,
        max_terms: Optional[int] = None,
        batch_size: Optional[int] = None,
        use_numba: Optional[bool] = None,
    ):
        """Evaluate theta(z | Omega).

        Parameters
        ----------
        z:
            Complex vector of length g.
        scaled:
            If True, return only the oscillatory sum, i.e.
            theta * exp(-pi Im(z)^T Im(Omega)^-1 Im(z)).  This avoids overflow
            for large imaginary z and is the quantity controlled by the paper's
            truncation bound.
        return_info:
            If True, return ``(value, ThetaInfo)``.
        max_terms:
            Safety cap on enumerated lattice points.
        batch_size:
            Override the evaluator's vectorized summation batch size.
        """
        z = _as_complex_vector(z)
        if z.shape != (self.g,):
            raise ValueError(f"z must have shape {(self.g,)}, got {z.shape}")
        x = np.real(z).astype(float)
        y = np.imag(z).astype(float)
        q = np.linalg.solve(self.Y, y)
        shift = _nearest_integer(q)
        frac = q - shift
        center = -frac

        run_numba = self.use_numba if use_numba is None else bool(use_numba and _NUMBA_AVAILABLE)
        if run_numba:
            mr = -1 if max_terms is None else int(max_terms)
            re, im, terms, status = _sum_theta_numba(
                self.T, self.X, x, center, shift.astype(np.float64), self.radius_lattice, mr
            )
            if status == 1:
                raise RuntimeError(f"ellipsoid enumeration exceeded max_terms={max_terms}")
            if status == 2:
                raise ValueError("T must have positive diagonal")
            osc = complex(re, im)
        else:
            osc, terms = _sum_theta_over_ellipsoid(
                T=self.T,
                X=self.X,
                x=x,
                center=center,
                shift=shift,
                frac=frac,
                radius=self.radius_lattice,
                batch_size=self.batch_size if batch_size is None else int(batch_size),
                max_terms=max_terms,
            )

        growth_exponent = math.pi * float(y @ q)
        if scaled:
            value = osc
        else:
            if growth_exponent > math.log(np.finfo(float).max):
                value = complex(math.inf, math.inf)
            else:
                value = math.exp(growth_exponent) * osc

        if return_info:
            info = ThetaInfo(
                genus=self.g,
                epsilon=self.epsilon,
                error_mode=self.error_mode,
                rho=self.rho,
                radius_R=self.R,
                radius_lattice=self.radius_lattice,
                terms=int(terms),
                growth_exponent=growth_exponent,
                scaled_error_bound=self.scaled_error_bound,
                center=center,
                shift=shift,
                frac_shift=frac,
            )
            return value, info
        return value

    __call__ = theta


def riemann_theta(
    z: ArrayLike,
    Omega: ArrayLike,
    *,
    epsilon: float = 1e-12,
    error_mode: ErrorMode = "fill",
    scaled: bool = False,
    return_info: bool = False,
    max_svp_points: Optional[int] = None,
    max_terms: Optional[int] = None,
    batch_size: int = 65536,
    use_numba: Optional[bool] = None,
):
    """One-shot Riemann theta evaluation.

    For repeated evaluations with the same Omega, instantiate
    ``RiemannThetaEvaluator`` once and call it for each z.

    ``error_mode='fill'`` is the default because the paper presents it as a
    much sharper practical estimate in moderate/high genus.  Use
    ``error_mode='rigorous'`` for the conservative 100% bound.
    """
    z = _as_complex_vector(z)
    evaluator = RiemannThetaEvaluator(
        Omega,
        epsilon=epsilon,
        error_mode=error_mode,
        max_svp_points=max_svp_points,
        batch_size=batch_size,
        use_numba=use_numba,
    )
    return evaluator.theta(z, scaled=scaled, return_info=return_info, max_terms=max_terms, use_numba=use_numba)


# Reference implementation from the prompt, kept for testing/convenience.
def _get_vectors_with_sq_norm(n: int, S: int):
    if n == 1:
        root = math.isqrt(S)
        if root * root == S:
            yield (root,)
            if root != 0:
                yield (-root,)
        return
    max_val = math.isqrt(S)
    for v in range(-max_val, max_val + 1):
        remainder = S - v * v
        for rest in _get_vectors_with_sq_norm(n - 1, remainder):
            yield (v,) + rest


def z_n_ordered_by_norm(n: int):
    if n < 1:
        raise ValueError("Dimension n must be a positive integer.")
    S = 0
    while True:
        yield from _get_vectors_with_sq_norm(n, S)
        S += 1


def riemann_theta_naive(z: ArrayLike, Omega: ArrayLike, max_sq_norm: int = 10, max_n_terms: Optional[int] = None) -> complex:
    z = np.asarray(z, dtype=np.complex128)
    Omega = np.asarray(Omega, dtype=np.complex128)
    g = len(z)
    if Omega.shape != (g, g):
        raise ValueError(f"Omega must be a {g}x{g} matrix.")
    if not np.allclose(Omega, Omega.T):
        raise ValueError("Omega must be symmetric.")
    if np.any(np.linalg.eigvalsh(np.imag(Omega)) <= 0):
        raise ValueError("Imaginary part of Omega must be positive-definite.")

    theta_sum = 0.0 + 0.0j
    n_terms = 0
    for vec in z_n_ordered_by_norm(g):
        norm_sq = sum(x * x for x in vec)
        if (norm_sq > max_sq_norm) or (max_n_terms is not None and n_terms >= max_n_terms):
            break
        n_array = np.array(vec, dtype=float)
        quadratic_part = n_array @ Omega @ n_array
        linear_part = n_array @ z
        theta_sum += np.exp(np.pi * 1j * quadratic_part + 2 * np.pi * 1j * linear_part)
        n_terms += 1
    return complex(theta_sum)
